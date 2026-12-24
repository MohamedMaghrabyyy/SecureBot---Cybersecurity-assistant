"""Eval runner, part 1: one run config over one local eval set (build-spec.md §6).

For each question: retrieve -> fill the context -> (answerable rows) judge the top 10 ranked
chunks plus every context chunk (yes/no, cached) -> score: context recall and MRR against the
question's seed sections, context precision and precision@5 from the judge's labels
(eval/ranking_metrics.py). Writes `results/<set>/<run name>.json` and an `eval_runs` row.
End-to-end runs (step 7, `run.mode: end_to_end`) answer each question with the Answerer and
add answer-quality scores (eval/generation_metrics.py). Part 2, the LangFuse
experiment, is `langfuse_experiment.publish_run` (`securebot eval publish`), run on the
saved file.

Every question's ranked and context chunk IDs are saved, so `rescore` can re-score a run
(after a metric change) without searching or judging again.
"""

import json
import subprocess
from dataclasses import asdict
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from securebot import tracing
from securebot.eval.generation_metrics import GEN_METRICS, summarize
from securebot.eval.ranking_metrics import (DEFAULT_K, SeedRegions, average_precision_at_k,
                                            context_precision, context_recall, mean,
                                            precision_at_k, rank_sections, recall_at_k,
                                            reciprocal_rank)
from securebot.eval.relevance_judge import LabelStore, RelevanceJudge, chunk_hash
from securebot.retrieve.context import assemble_context, count_tokens
from securebot.retrieve.filters import resolve_filters
from securebot.types import Chunk

RESULTS_DIR = Path("results")
METRICS = ("context_recall", "context_precision", "recall@5", "recall@10", "precision@5",
           "precision@10", "rr", "ap@10")
RENAMED = {"rr": "mrr", "ap@10": "map@10"}  # per-question name -> run-level (mean) name
DROPPED_GEN = ("ragas_context_precision", "ragas_context_recall")  # removed 2026-12-24

class ResultExistsError(RuntimeError):
    pass


class MissingLabelError(RuntimeError):
    """A chunk the scoring needs has no label yet (run `rescore --label`)."""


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


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    return {"git_sha": git("rev-parse", "HEAD") or None,
            "git_dirty": bool(git("status", "--porcelain"))}


def score_question(rec: dict, labels: dict[str, bool], index: ChunkIndex,
                   regions: SeedRegions) -> dict:
    """Context recall and RR from the seed sections (no judge); context precision and
    precision@5 from the judge's labels of the chunks themselves."""
    def load(cid: str, h: str | None = None) -> Chunk:
        c = index.by_id.get(cid)
        if c is None or (h is not None and chunk_hash(c.text) != h):
            raise RuntimeError(f"{rec['id']}: chunk {cid} changed since the run (re-indexed?)")
        return c

    def label(c: Chunk) -> bool:
        v = labels.get(chunk_hash(c.text))
        if v is None:
            raise MissingLabelError(f"{rec['id']}: chunk {c.chunk_id} has no label")
        return bool(v)

    ctx = [load(cid, h) for cid, h in zip(rec["context_chunk_ids"], rec["context_chunk_hashes"])]
    ranked = [load(cid) for cid in rec["ranked_chunk_ids"][:DEFAULT_K]]
    seeds = rec["seed_sections"]
    ranked_labels = [label(c) for c in ranked]
    return {
        "context_recall": context_recall(ctx, seeds, regions),
        "context_precision": context_precision([label(c) for c in ctx]),
        "recall@5": recall_at_k(ranked, seeds, regions, 5),
        "recall@10": recall_at_k(ranked, seeds, regions, 10),
        "precision@5": precision_at_k(ranked_labels, 5),
        "precision@10": precision_at_k(ranked_labels, 10),
        "rr": reciprocal_rank(ranked, seeds, regions, DEFAULT_K),
        "ap@10": average_precision_at_k(ranked, seeds, regions, DEFAULT_K),
        "relevant_context_chunks": sum(label(c) for c in ctx),
        "context_chunks": len(ctx),
    }


def aggregate(per_question: list[dict]) -> dict:
    answerable = [r for r in per_question if r["answerable"]]
    out = {m: mean([r["scores"][m] for r in answerable]) for m in METRICS}
    for old, new in RENAMED.items():
        out[new] = out.pop(old)
    out |= {
        "n_questions": len(per_question),
        "n_answerable": len(answerable),
        "context_tokens_mean": mean([r["context_tokens"] for r in answerable]),
        "context_tokens_max": max((r["context_tokens"] for r in answerable), default=0),
        "latency_ms_mean": mean([r["latency_ms"] for r in per_question]),
    }
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in answerable:
        by_type[r["type"]].append(r)
    out["by_type"] = {t: {"n": len(rs),
                          **{RENAMED.get(m, m): mean([r["scores"][m] for r in rs])
                             for m in METRICS}}
                      for t, rs in sorted(by_type.items())}
    gen = summarize(per_question)
    if gen:
        out["generation"] = gen
    return out


def _judge_all(judge: RelevanceJudge, row: dict, chunks: list[Chunk], workers: int) -> None:
    """Make sure every chunk has a label. Cached labels cost nothing; several calls run at
    a time."""
    unique = list(dict.fromkeys(c.text for c in chunks))
    def one(t: str) -> bool:
        return judge.judge(row["id"], row["question"], row["reference_answer"], t)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, unique))  # re-raises the first error


def _judged_chunks(rec: dict, index: ChunkIndex) -> list[Chunk]:
    """The chunks a run judges for a question: its top 10 ranked plus its context."""
    ids = rec["ranked_chunk_ids"][:DEFAULT_K] + rec["context_chunk_ids"]
    return [index.by_id[i] for i in dict.fromkeys(ids)]


def label_run(path: Path, judge: RelevanceJudge, rows: list[dict], index: ChunkIndex,
              workers: int) -> None:
    """Judge whatever a saved run still lacks with the current judge (a new prompt version
    or model: the run then switches to this judge, so `rescore` accepts it). Calls the judge
    LLM only for labels not in the cache."""
    path = Path(path)
    result = json.loads(path.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in rows}
    for rec in result["per_question"]:
        if rec["answerable"]:
            _judge_all(judge, by_id[rec["id"]], _judged_chunks(rec, index), workers)
    current = {"model": judge.model, "prompt_version": judge.prompt_version}
    if result["judge"] != current:
        result["judge"] = current
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_experiment(set_name: str, cfg: dict, rows: list[dict], retriever, judge: RelevanceJudge,
                   store: LabelStore, index: ChunkIndex, regions: SeedRegions,
                   results_dir: Path = RESULTS_DIR, force: bool = False, conn=None,
                   answerer=None, generation=None) -> dict:
    """`answerer` (an Answerer over `retriever`) and `generation` (a GenerationScorer) are
    needed for end-to-end runs only."""
    run = cfg["run"]
    e2e = run["mode"] == "end_to_end"
    if e2e and (answerer is None or generation is None):
        raise ValueError("an end-to-end run needs an answerer and a generation scorer")
    out_path = Path(results_dir) / set_name / f"{run['name']}.json"
    if out_path.exists() and not force:
        raise ResultExistsError(f"{out_path} exists; pass --force to replace it")
    workers = cfg["eval"]["judge_workers"]

    per_question = []
    contexts: dict[str, list[str]] = {}
    for row in rows:
        with tracing.span("question", run=run["name"], dataset=set_name, question_id=row["id"],
                          question_type=row["type"]) as s:
            t0 = time.perf_counter()
            filters = resolve_filters(row["question"], None, cfg)
            if e2e:
                ans = answerer.answer(row["question"], filters)
                cands, ctx = answerer.last_candidates, ans.context
            else:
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
            tr = getattr(retriever, "last_transform", None)
            if tr is not None and cfg.get("query_transform", "none") != "none":
                rec["query_strings"] = tr.query_strings  # the HyDE passage is kept for reading only
                rec["hyde_passage"] = tr.hyde_passage
            if e2e:
                rec |= {"answer": ans.text, "refused": ans.refused,
                        "refusal_gate": ans.refusal_gate,
                        "citations": [asdict(c) for c in ans.citations],
                        "timings_ms": ans.timings_ms}
                contexts[row["id"]] = [c.chunk.text for c in ctx]
            if row["answerable"]:
                _judge_all(judge, row, [c.chunk for c in cands[:DEFAULT_K]] +
                           [c.chunk for c in ctx], workers)
            s.update(output=rec["context_chunk_ids"], context_tokens=rec["context_tokens"])
        per_question.append(rec)

    if e2e:
        generation.score(per_question, {r["id"]: r for r in rows}, contexts)
        for rec in per_question:
            for name in GEN_METRICS + ("refusal_correct",):
                if rec["generation"].get(name) is not None:
                    tracing.score(rec.get("trace_id"), name, rec["generation"][name])

    result = {"run_name": run["name"], "dataset": set_name, "step": run["step"],
              "mode": run["mode"], "created_at": datetime.now(timezone.utc).isoformat(),
              **git_state(), "corpus_commit": cfg["corpus"]["commit"],
              "judge": {"model": judge.model, "prompt_version": judge.prompt_version},
              "config": cfg, "per_question": per_question}
    _score_and_save(result, judge, store, index, regions, out_path, conn)
    return result


def rescore(path: Path, judge: RelevanceJudge, store: LabelStore, index: ChunkIndex,
            regions: SeedRegions, conn=None, rows: list[dict] | None = None) -> dict:
    """Re-score a saved run with the current metrics; no search, no LLM. Runs saved before
    seed sections were stored get them from `rows` (default: data/<dataset>.jsonl)."""
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    if result["judge"] != {"model": judge.model, "prompt_version": judge.prompt_version}:
        raise ValueError(f"{path} was judged with {result['judge']}, not this judge")
    for r in result["per_question"]:
        for name in DROPPED_GEN:  # Ragas context metrics, dropped 2026-12-24
            r.get("generation", {}).pop(name, None)
    if any("seed_sections" not in r for r in result["per_question"]):
        if rows is None:
            from securebot.eval.validate_testset import load_rows
            rows = load_rows(result["dataset"])
        seeds = {r["id"]: r["seed_sections"] for r in rows}
        for r in result["per_question"]:
            r.setdefault("seed_sections", seeds[r["id"]])
    result["rescored_at"] = datetime.now(timezone.utc).isoformat()
    _score_and_save(result, judge, store, index, regions, Path(path), conn)
    return result


def _score_and_save(result: dict, judge, store, index, regions, out_path: Path, conn) -> None:
    for rec in result["per_question"]:
        if rec["answerable"]:
            labels = store.labels(rec["id"], judge.prompt_version, judge.model)
            rec["scores"] = score_question(rec, labels, index, regions)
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
