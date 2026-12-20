"""Dense search over one chunking strategy's embeddings in pgvector (design.md §5, §6 step 3).

Two methods, chosen by `dense.search` in config.yaml:

- `exact` (default): Postgres compares the question vector with every stored vector of the
  strategy and keeps the k closest by cosine distance. No index is used.
- `hnsw` (the default since 2026-12-20, after step 2b): the approximate HNSW index of that
  strategy (sql/003_hnsw_index.sql), with `dense.hnsw.ef_search` (must be >= k: HNSW
  returns at most ef_search rows). Iterative scan stays off.

Filters: search, then cut (decided 2026-12-20, same rule as BM25). The top k of the whole
strategy are found first; the chunks the filters forbid are then dropped and nothing is
refilled, so a filtered search returns at most k.
"""

from typing import Any

import numpy as np

from securebot.retrieve.filters import chunk_mask, keep_allowed
from securebot.types import Chunk

SEARCH_METHODS = ("exact", "hnsw")


def _exact_sql() -> str:
    # the join and the tie-break on chunk_id keep the planner off any HNSW index
    sql = ("SELECT e.chunk_id, 1 - (e.embedding <=> %(vec)s) AS sim"
           " FROM chunk_embeddings e JOIN chunks c ON c.chunk_id = e.chunk_id"
           " WHERE c.strategy = %(strategy)s AND e.model = %(model)s"
           " AND e.with_prefix = %(with_prefix)s")
    return sql + " ORDER BY e.embedding <=> %(vec)s, e.chunk_id LIMIT %(k)s"


def _hnsw_sql() -> str:
    # the WHERE clause repeats the partial index predicate, so the planner can use it;
    # ordering by distance alone is what the index serves
    sql = ("SELECT e.chunk_id, 1 - (e.embedding <=> %(vec)s) AS sim FROM chunk_embeddings e"
           " WHERE e.model = %(model)s AND NOT e.with_prefix AND e.chunk_id LIKE %(prefix)s")
    return sql + " ORDER BY e.embedding <=> %(vec)s LIMIT %(k)s"


def _params(vec, strategy, model, k, with_prefix) -> dict:
    return {"vec": vec, "strategy": strategy, "model": model, "k": k,
            "with_prefix": with_prefix, "prefix": f"{strategy}-%"}


def set_hnsw_options(conn: Any, hnsw: dict) -> None:
    """Session settings for HNSW queries on this connection (iterative scan always off:
    search, then cut)."""
    # enable_seqscan off: with a few thousand rows the planner may prefer a full scan,
    # which would quietly turn the HNSW experiment back into exact search
    conn.execute("SELECT set_config('hnsw.ef_search', %s, false),"
                 " set_config('hnsw.iterative_scan', 'off', false),"
                 " set_config('enable_seqscan', 'off', false)",
                 (str(int(hnsw["ef_search"])),))


def dense_search(conn: Any, vec: np.ndarray, strategy: str, model: str, k: int,
                 with_prefix: bool = False, search: str = "exact") -> list[tuple[str, float]]:
    """(chunk_id, cosine similarity), best first, at most k, over every chunk of the strategy
    (filters are applied afterwards by the caller). For `hnsw`, call `set_hnsw_options` first."""
    if search == "exact":
        sql = _exact_sql()
    elif search == "hnsw":
        if with_prefix:
            raise ValueError("the HNSW indexes cover embeddings without prefix only")
        sql = _hnsw_sql()
    else:
        raise ValueError(f"dense.search must be one of {SEARCH_METHODS}")
    rows = conn.execute(sql, _params(vec, strategy, model, k, with_prefix)).fetchall()
    return [(cid, float(sim)) for cid, sim in rows]


def query_plan(conn: Any, strategy: str, model: str, search: str, dims: int = 768) -> str:
    """EXPLAIN text of the query `dense_search` would run (to check which index it uses)."""
    sql = _exact_sql() if search == "exact" else _hnsw_sql()
    vec = np.full(dims, 1 / np.sqrt(dims), dtype=np.float32)
    rows = conn.execute("EXPLAIN " + sql, _params(vec, strategy, model, 50, False))
    return "\n".join(r[0] for r in rows.fetchall())


class DenseRetriever:
    """Embeds the question (with the model's instruction) and searches one strategy."""

    def __init__(self, chunks: list[Chunk], cfg: dict, embedder: Any, conn: Any):
        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        self.strategy = chunks[0].strategy if chunks else None
        self.model = cfg["models"]["embedding"]
        dense = cfg.get("dense", {"search": "exact"})
        self.search_method = dense["search"]
        if self.search_method not in SEARCH_METHODS:
            raise ValueError(f"dense.search must be one of {SEARCH_METHODS}")
        self.embedder = embedder
        self.conn = conn
        if self.search_method == "hnsw":
            set_hnsw_options(conn, dense["hnsw"])
            if "hnsw_" not in query_plan(conn, self.strategy, self.model, "hnsw"):
                # without the index the query would quietly run as an exact scan
                raise RuntimeError(f"no HNSW index serves {self.strategy!r} for {self.model!r};"
                                   " apply sql/003_hnsw_index.sql")

    def search(self, question: str, k: int, filters: dict | None = None,
               passage: bool = False) -> list[tuple[Chunk, float]]:
        """The top k chunks, minus those the filters forbid (search, then cut: at most k).
        `filters` are already resolved (resolve_filters). `passage=True` embeds the text as a
        passage, without the query instruction (HyDE, design §7)."""
        mask = chunk_mask(self.chunks, filters)
        if mask is not None and not mask.any():
            return []  # nothing can pass: skip the model call
        vec = (self.embedder.embed_passages([question])[0] if passage
               else self.embedder.embed_query(question))
        hits = dense_search(self.conn, vec, self.strategy, self.model, k,
                            search=self.search_method)
        return keep_allowed([(self.by_id[cid], sim) for cid, sim in hits], filters)
