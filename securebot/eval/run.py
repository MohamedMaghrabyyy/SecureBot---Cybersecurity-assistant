"""Eval runner, part 1: one run config over one local eval set (build-spec.md §6).

For each question: retrieve -> fill the context -> (answerable rows) judge the top 10 ranked
chunks plus every context chunk, and each section slice of a relevant multi-section chunk
(eval/slices.py) -> score against the pooled relevant sections. Writes
`results/<set>/<run name>.json` and an `eval_runs` row. Retrieval mode only (steps 0-6);
end-to-end runs (step 7) come later. Part 2, the LangFuse experiment, is
`langfuse_experiment.publish_run` (`securebot eval publish`), run on the saved file.

Every question's ranked sections and context chunk IDs are saved, so `rescore` can re-score
a run against the grown pool at the end of a stage without searching or judging again.
"""

import json
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from securebot import tracing
from securebot.eval.ranking_metrics import (DEFAULT_K, SectionSpans, average_precision_at_k,
                                            mean, rank_sections, recall_at_budget,
                                            reciprocal_rank, seed_recall)
from securebot.eval.relevance_judge import LabelStore, RelevanceJudge, chunk_hash
from securebot.eval.slices import credited_sections, slices_to_judge
from securebot.retrieve.context import assemble_context, count_tokens
from securebot.retrieve.filters import resolve_filters
from securebot.types import Chunk

RESULTS_DIR = Path("results")
METRICS = ("recall@budget", "rr", "ap@10", "seed_recall")


class ResultExistsError(RuntimeError):
    pass


@dataclass
class ChunkIndex:
    """Every chunk of every strategy: by ID (to reload a saved context) and by text hash
    (labels are keyed by text hash, so this turns a label back into chunks)."""
    by_id: dict[str, Chunk]
    by_hash: dict[str, list[Chunk]]

    @classmethod
    def from_chunks(cls, chunks: list[Chunk]) -> "ChunkIndex":
        by_hash: dict[str, list[Chunk]] = defaultdict(list)
        for c in chunks:
            by_hash[chunk_hash(c.text)].append(c)
        return cls({c.chunk_id: c for c in chunks}, dict(by_hash))

    @classmethod
    def from_db(cls, conn) -> "ChunkIndex":
        from securebot.index import db
        strategies = ("fixed", "overlap", "structure", "hier_child", "hier_parent")
        return cls.from_chunks([c for s in strategies for c in db.load_chunks(conn, s)])


def pooled_relevant(labels: dict[str, bool], index: ChunkIndex, spans: SectionSpans) -> set[str]:
    """Sections credited by any chunk judged relevant for this question by any run so far
    (`labels` = every label of the question). Slice labels map to no chunk and are only
    read through their chunk."""
    out: set[str] = set()
    for h, relevant in labels.items():
        if relevant:
            for c in index.by_hash.get(h, []):
                out |= credited_sections(c, spans, labels)
    return out


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    return {"git_sha": git("rev-parse", "HEAD") or None,
            "git_dirty": bool(git("status", "--porcelain"))}


def score_question(rec: dict, relevant: set[str], labels: dict[str, bool], index: ChunkIndex,
                   spans: SectionSpans) -> dict:
    """recall@budget credits a section when a context chunk gives relevant evidence for it
    (its slice is relevant, whatever its share); RR and AP@10 rank sections by the 30% rule."""
    ctx_chunks = []
    for cid, h in zip(rec["context_chunk_ids"], rec["context_chunk_hashes"]):
        c = index.by_id.get(cid)
        if c is None or chunk_hash(c.text) != h:
            raise RuntimeError(f"{rec['id']}: chunk {cid} changed since the run (re-indexed?)")
        ctx_chunks.append(c)
    credited: set[str] = set()
    for c in ctx_chunks:
        credited |= credited_sections(c, spans, labels)
    by_share = {sid for c in ctx_chunks for sid in c.section_ids}
    return {
        "recall@budget": recall_at_budget(credited, relevant),
        "rr": reciprocal_rank(rec["ranked_sections"], relevant, DEFAULT_K),
        "ap@10": average_precision_at_k(rec["ranked_sections"], relevant, DEFAULT_K),
        # judge-free check: the seed sections the reference answer came from, any overlap
        "seed_recall": seed_recall(ctx_chunks, rec["seed_sections"], spans),
        "credited_sections": sorted(credited),
        # credited only thanks to slices: the 30% share rule would not have counted them
        "below_share_sections": sorted(credited - by_share),
        "pool_size": len(relevant),
    }


def aggregate(per_question: list[dict]) -> dict:
    answerable = [r for r in per_question if r["answerable"]]
    out = {m: mean([r["scores"][m] for r in answerable]) for m in METRICS}
    out["mrr"], out["map@10"] = out.pop("rr"), out.pop("ap@10")
    out |= {
        "n_questions": len(per_question),
        "n_answerable": len(answerable),
        "below_share_total": sum(len(r["scores"]["below_share_sections"]) for r in answerable),
        "questions_with_below_share": sum(bool(r["scores"]["below_share_sections"])
                                          for r in answerable),
        "context_tokens_mean": mean([r["context_tokens"] for r in answerable]),
        "context_tokens_max": max((r["context_tokens"] for r in answerable), default=0),
        "latency_ms_mean": mean([r["latency_ms"] for r in per_question]),
    }
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in answerable:
        by_type[r["type"]].append(r)
    out["by_type"] = {t: {"n": len(rs), "recall@budget": mean([r["scores"]["recall@budget"] for r in rs]),
                          "mrr": mean([r["scores"]["rr"] for r in rs]),
                          "map@10": mean([r["scores"]["ap@10"] for r in rs]),
                          "seed_recall": mean([r["scores"]["seed_recall"] for r in rs])}
                      for t, rs in sorted(by_type.items())}
    return out


def _judge_all(judge: RelevanceJudge, row: dict, chunks: list[Chunk], workers: int,
               index: ChunkIndex, spans: SectionSpans) -> None:
    """Make sure every chunk has a label, then every section slice of each relevant chunk
    that spans several sections (also for other chunks with the same text). Cached labels
    cost nothing; several calls run at a time."""
    def judge_texts(texts) -> dict[str, bool]:
        unique = list(dict.fromkeys(texts))
        def one(t: str) -> bool:
            return judge.judge(row["id"], row["question"], row["reference_answer"], t)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return dict(zip(unique, pool.map(one, unique)))  # re-raises the first error

    verdicts = judge_texts(c.text for c in chunks)
    slices = []
    for text, relevant in verdicts.items():
        if relevant:
            for c in index.by_hash.get(chunk_hash(text), []) or [x for x in chunks if x.text == text]:
                slices += slices_to_judge(c, spans)
    judge_texts(slices)


def _judged_chunks(rec: dict, index: ChunkIndex) -> list[Chunk]:
    """The chunks a run judges for a question: its top 10 ranked plus its context."""
    ids = rec["ranked_chunk_ids"][:DEFAULT_K] + rec["context_chunk_ids"]
    return [index.by_id[i] for i in dict.fromkeys(ids)]


def label_run(path: Path, judge: RelevanceJudge, rows: list[dict], index: ChunkIndex,
              spans: SectionSpans, workers: int) -> None:
    """Judge whatever a saved run still lacks (e.g. section slices added after it ran).
    Calls the judge LLM only for labels not in the cache."""
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in rows}
    for rec in result["per_question"]:
        if rec["answerable"]:
            _judge_all(judge, by_id[rec["id"]], _judged_chunks(rec, index), workers, index, spans)


def run_experiment(set_name: str, cfg: dict, rows: list[dict], retriever, judge: RelevanceJudge,
                   store: LabelStore, index: ChunkIndex, spans: SectionSpans,
                   results_dir: Path = RESULTS_DIR, force: bool = False, conn=None) -> dict:
    run = cfg["run"]
    if run["mode"] != "retrieval":
        raise NotImplementedError("end-to-end runs (step 7) need generation (M6)")
    out_path = Path(results_dir) / set_name / f"{run['name']}.json"
    if out_path.exists() and not force:
        raise ResultExistsError(f"{out_path} exists; pass --force to replace it")
    workers = cfg["eval"]["judge_workers"]

    per_question = []
    for row in rows:
        with tracing.span("question", run=run["name"], dataset=set_name, question_id=row["id"],
                          question_type=row["type"]) as s:
            t0 = time.perf_counter()
            filters = resolve_filters(row["question"], None, cfg)
            cands = retriever.retrieve(row["question"], filters)
            ctx = assemble_context(cands, cfg, retriever.parents)
            latency_ms = round((time.perf_counter() - t0) * 1000)
            rec = {"id": row["id"], "type": row["type"], "answerable": row["answerable"],
                   "seed_sections": row["seed_sections"], "filters": filters, "latency_ms": latency_ms,
                   "ranked_chunk_ids": [c.chunk.chunk_id for c in cands],
                   "ranked_sections": rank_sections(cands),
                   "context_chunk_ids": [c.chunk.chunk_id for c in ctx],
                   "context_chunk_hashes": [chunk_hash(c.chunk.text) for c in ctx],
                   "context_sections": rank_sections(ctx),
                   "context_tokens": count_tokens(ctx),
                   "trace_id": tracing.current_trace_id()}
            if row["answerable"]:
                _judge_all(judge, row, [c.chunk for c in cands[:DEFAULT_K]] +
                           [c.chunk for c in ctx], workers, index, spans)
            s.update(output=rec["context_chunk_ids"], context_tokens=rec["context_tokens"])
        per_question.append(rec)

    result = {"run_name": run["name"], "dataset": set_name, "step": run["step"],
              "mode": run["mode"], "created_at": datetime.now(timezone.utc).isoformat(),
              **git_state(), "corpus_commit": cfg["corpus"]["commit"],
              "judge": {"model": judge.model, "prompt_version": judge.prompt_version},
              "config": cfg, "per_question": per_question}
    _score_and_save(result, judge, store, index, spans, out_path, conn)
    return result


def rescore(path: Path, judge: RelevanceJudge, store: LabelStore, index: ChunkIndex,
            spans: SectionSpans, conn=None, rows: list[dict] | None = None) -> dict:
    """Re-score a saved run against the current pool (end of a stage); no search, no LLM.
    Runs saved before seed recall existed get their seed sections from `rows` (default:
    data/<dataset>.jsonl)."""
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    if result["judge"] != {"model": judge.model, "prompt_version": judge.prompt_version}:
        raise ValueError(f"{path} was judged with {result['judge']}, not this judge")
    if any("seed_sections" not in r for r in result["per_question"]):
        if rows is None:
            from securebot.eval.validate_testset import load_rows
            rows = load_rows(result["dataset"])
        seeds = {r["id"]: r["seed_sections"] for r in rows}
        for r in result["per_question"]:
            r.setdefault("seed_sections", seeds[r["id"]])
    result["rescored_at"] = datetime.now(timezone.utc).isoformat()
    _score_and_save(result, judge, store, index, spans, Path(path), conn)
    return result


def _score_and_save(result: dict, judge, store, index, spans, out_path: Path, conn) -> None:
    for rec in result["per_question"]:
        if rec["answerable"]:
            labels = store.labels(rec["id"], judge.prompt_version, judge.model)
            rel = pooled_relevant(labels, index, spans)
            rec["scores"] = score_question(rec, rel, labels, index, spans)
            for name in METRICS:
                tracing.score(rec.get("trace_id"), name, rec["scores"][name])
    result["metrics"] = aggregate(result["per_question"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if conn is not None:
        save_eval_run(conn, result)


def save_eval_run(conn, result: dict) -> None:
    """One eval_runs row per run or rescore (the run name is inside config.run.name)."""
    conn.execute(
        "INSERT INTO eval_runs (git_sha, dataset, config, metrics, per_question)"
        " VALUES (%s, %s, %s, %s, %s)",
        (result["git_sha"], result["dataset"], json.dumps(result["config"]),
         json.dumps(result["metrics"]), json.dumps(result["per_question"])),
    )
    conn.commit()
