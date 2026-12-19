"""Eval runner, part 1: one run config over one local eval set (build-spec.md §6).

For each question: retrieve -> fill the context -> (answerable rows) judge the top 10 ranked
chunks plus every context chunk -> score against the pooled relevant sections. Writes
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
                                            hidden_relevant_sections, mean, rank_sections,
                                            recall_at_budget, reciprocal_rank)
from securebot.eval.relevance_judge import LabelStore, RelevanceJudge, chunk_hash
from securebot.retrieve.context import assemble_context, count_tokens
from securebot.retrieve.filters import resolve_filters
from securebot.types import Chunk

RESULTS_DIR = Path("results")
METRICS = ("recall@budget", "rr", "ap@10", "recall_with_hidden")


class ResultExistsError(RuntimeError):
    pass


@dataclass
class ChunkIndex:
    """Every chunk of every strategy: by ID (to reload a saved context) and by text hash
    (labels are keyed by text hash, so this turns a label into sections)."""
    by_id: dict[str, Chunk]
    hash_to_sections: dict[str, set[str]]

    @classmethod
    def from_chunks(cls, chunks: list[Chunk]) -> "ChunkIndex":
        h2s: dict[str, set[str]] = defaultdict(set)
        for c in chunks:
            h2s[chunk_hash(c.text)].update(c.section_ids)
        return cls({c.chunk_id: c for c in chunks}, dict(h2s))

    @classmethod
    def from_db(cls, conn) -> "ChunkIndex":
        from securebot.index import db
        strategies = ("fixed", "overlap", "structure", "hier_child", "hier_parent")
        return cls.from_chunks([c for s in strategies for c in db.load_chunks(conn, s)])


def pooled_relevant(store: LabelStore, judge: RelevanceJudge, question_id: str,
                    index: ChunkIndex) -> set[str]:
    """Sections of every chunk judged relevant for this question by any run so far."""
    out: set[str] = set()
    for h in store.relevant_hashes(question_id, judge.prompt_version, judge.model):
        out |= index.hash_to_sections.get(h, set())
    return out


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    return {"git_sha": git("rev-parse", "HEAD") or None,
            "git_dirty": bool(git("status", "--porcelain"))}


def score_question(rec: dict, relevant: set[str], index: ChunkIndex,
                   spans: SectionSpans) -> dict:
    ctx_chunks = []
    for cid, h in zip(rec["context_chunk_ids"], rec["context_chunk_hashes"]):
        c = index.by_id.get(cid)
        if c is None or chunk_hash(c.text) != h:
            raise RuntimeError(f"{rec['id']}: chunk {cid} changed since the run (re-indexed?)")
        ctx_chunks.append(c)
    hidden = hidden_relevant_sections(ctx_chunks, relevant, spans)
    return {
        "recall@budget": recall_at_budget(rec["context_sections"], relevant),
        "rr": reciprocal_rank(rec["ranked_sections"], relevant, DEFAULT_K),
        "ap@10": average_precision_at_k(rec["ranked_sections"], relevant, DEFAULT_K),
        "recall_with_hidden": recall_at_budget(set(rec["context_sections"]) | hidden, relevant),
        "hidden_sections": sorted(hidden),
        "pool_size": len(relevant),
    }


def aggregate(per_question: list[dict]) -> dict:
    answerable = [r for r in per_question if r["answerable"]]
    out = {m: mean([r["scores"][m] for r in answerable]) for m in METRICS}
    out["mrr"], out["map@10"] = out.pop("rr"), out.pop("ap@10")
    out |= {
        "n_questions": len(per_question),
        "n_answerable": len(answerable),
        "hidden_sections_total": sum(len(r["scores"]["hidden_sections"]) for r in answerable),
        "questions_with_hidden": sum(bool(r["scores"]["hidden_sections"]) for r in answerable),
        "context_tokens_mean": mean([r["context_tokens"] for r in answerable]),
        "context_tokens_max": max((r["context_tokens"] for r in answerable), default=0),
        "latency_ms_mean": mean([r["latency_ms"] for r in per_question]),
    }
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in answerable:
        by_type[r["type"]].append(r)
    out["by_type"] = {t: {"n": len(rs), "recall@budget": mean([r["scores"]["recall@budget"] for r in rs]),
                          "mrr": mean([r["scores"]["rr"] for r in rs]),
                          "map@10": mean([r["scores"]["ap@10"] for r in rs])}
                      for t, rs in sorted(by_type.items())}
    return out


def _judge_all(judge: RelevanceJudge, row: dict, chunks: list[Chunk], workers: int) -> None:
    """Make sure every chunk has a label (cached ones cost nothing), several at a time."""
    unique = list({chunk_hash(c.text): c for c in chunks}.values())
    def one(c: Chunk) -> bool:
        return judge.judge(row["id"], row["question"], row["reference_answer"], c.text)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, unique))  # re-raises the first error; labels already stored stay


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
                   "filters": filters, "latency_ms": latency_ms,
                   "ranked_chunk_ids": [c.chunk.chunk_id for c in cands],
                   "ranked_sections": rank_sections(cands),
                   "context_chunk_ids": [c.chunk.chunk_id for c in ctx],
                   "context_chunk_hashes": [chunk_hash(c.chunk.text) for c in ctx],
                   "context_sections": rank_sections(ctx),
                   "context_tokens": count_tokens(ctx),
                   "trace_id": tracing.current_trace_id()}
            if row["answerable"]:
                _judge_all(judge, row, [c.chunk for c in cands[:DEFAULT_K]] +
                           [c.chunk for c in ctx], workers)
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
            spans: SectionSpans, conn=None) -> dict:
    """Re-score a saved run against the current pool (end of a stage); no search, no LLM."""
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    if result["judge"] != {"model": judge.model, "prompt_version": judge.prompt_version}:
        raise ValueError(f"{path} was judged with {result['judge']}, not this judge")
    result["rescored_at"] = datetime.now(timezone.utc).isoformat()
    _score_and_save(result, judge, store, index, spans, Path(path), conn)
    return result


def _score_and_save(result: dict, judge, store, index, spans, out_path: Path, conn) -> None:
    for rec in result["per_question"]:
        if rec["answerable"]:
            rel = pooled_relevant(store, judge, rec["id"], index)
            rec["scores"] = score_question(rec, rel, index, spans)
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
