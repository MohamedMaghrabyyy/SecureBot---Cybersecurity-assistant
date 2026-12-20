"""Step 2b: how close is HNSW to exact dense search? (design.md §9.3). No LLM, no judge.

For every question, chunking, HNSW setting and filter mode, the same question vector is
searched exactly and with HNSW, and the two top-k lists are compared:

- overlap@k / overlap@10: share of the exact top k (top 10) that HNSW also returns;
- rows: how many results each returns after the filter cut (search, then cut, decided
  2026-12-20: both take their top k of the whole strategy, then drop forbidden chunks);
- latency of each query, in milliseconds.

Filter modes: `none`; `auto` (the filters the pipeline would use, i.e. the framework
auto-filter when the question names a framework); `general_only` (exclude_framework, a
stricter filter that removes every framework sheet). The relevance scores of HNSW runs come
from ordinary eval runs with `dense.search: hnsw`; this only measures the search itself.
"""

import time
from collections import defaultdict
from statistics import mean
from typing import Any, Callable

from securebot.retrieve.dense import dense_search, set_hnsw_options
from securebot.retrieve.filters import chunk_mask, resolve_filters
from securebot.types import Chunk

FILTER_MODES = ("none", "auto", "general_only")


def _filters(mode: str, question: str, cfg: dict) -> dict | None:
    if mode == "none":
        return None
    if mode == "auto":
        return resolve_filters(question, None, {**cfg, "auto_framework_filter": True})
    return {"exclude_framework": True}


def _allowed(chunks: list[Chunk], filters: dict | None) -> set[str] | None:
    mask = chunk_mask(chunks, filters)
    return None if mask is None else {c.chunk_id for c, keep in zip(chunks, mask) if keep}


def _cut(hits: list[tuple[str, float]], allowed: set[str] | None) -> list[str]:
    return [cid for cid, _ in hits if allowed is None or cid in allowed]


def _timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000


def _p95(xs: list[float]) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))] if s else 0.0


def ann_check(conn: Any, embed_query: Callable[[str], Any], rows: list[dict],
              chunks_by_strategy: dict[str, list[Chunk]], model: str, settings: list[dict],
              k: int, cfg: dict, filter_modes=FILTER_MODES) -> dict:
    """Per-question comparisons plus a summary per (strategy, setting, filter mode)."""
    vecs = {r["id"]: embed_query(r["question"]) for r in rows}
    per_query = []
    for strategy, chunks in chunks_by_strategy.items():
        for mode in filter_modes:
            for r in rows:
                allowed = _allowed(chunks, _filters(mode, r["question"], cfg))
                if allowed is not None and not allowed:
                    continue
                conn.execute("RESET enable_seqscan")  # exact runs with the planner's defaults
                exact, t_exact = _timed(lambda: dense_search(conn, vecs[r["id"]], strategy,
                                                             model, k))
                exact_ids = _cut(exact, allowed)
                for s in settings:
                    set_hnsw_options(conn, s)
                    approx, t_hnsw = _timed(lambda: dense_search(
                        conn, vecs[r["id"]], strategy, model, k, search="hnsw"))
                    approx_ids = _cut(approx, allowed)
                    top = min(10, len(exact_ids))
                    per_query.append({
                        "strategy": strategy, "setting": _name(s), "filter": mode,
                        "question_id": r["id"], "exact_rows": len(exact_ids),
                        "hnsw_rows": len(approx_ids),
                        "overlap@k": (len(set(approx_ids) & set(exact_ids)) / len(exact_ids)
                                      if exact_ids else 1.0),
                        "overlap@10": (len(set(approx_ids[:10]) & set(exact_ids[:top])) / top
                                       if top else 1.0),
                        "same_order@10": approx_ids[:10] == exact_ids[:10],
                        "exact_ms": round(t_exact, 2), "hnsw_ms": round(t_hnsw, 2),
                    })
    conn.execute("RESET enable_seqscan")
    return {"k": k, "settings": settings, "per_query": per_query,
            "summary": summarize(per_query)}


def _name(s: dict) -> str:
    return f"ef_search={s['ef_search']}"


def summarize(per_query: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for q in per_query:
        groups[(q["strategy"], q["setting"], q["filter"])].append(q)
    out = []
    for (strategy, setting, mode), qs in groups.items():
        out.append({
            "strategy": strategy, "setting": setting, "filter": mode, "queries": len(qs),
            "overlap@k": mean(q["overlap@k"] for q in qs),
            "min_overlap@k": min(q["overlap@k"] for q in qs),
            "overlap@10": mean(q["overlap@10"] for q in qs),
            "same_order@10": sum(q["same_order@10"] for q in qs) / len(qs),
            "short_results": sum(q["hnsw_rows"] < q["exact_rows"] for q in qs),
            "min_hnsw_rows": min(q["hnsw_rows"] for q in qs),
            "exact_ms_mean": mean(q["exact_ms"] for q in qs), "exact_ms_p95": _p95([q["exact_ms"] for q in qs]),
            "hnsw_ms_mean": mean(q["hnsw_ms"] for q in qs), "hnsw_ms_p95": _p95([q["hnsw_ms"] for q in qs]),
        })
    return out
