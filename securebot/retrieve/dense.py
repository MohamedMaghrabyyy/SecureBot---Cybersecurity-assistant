"""Dense search over one chunking strategy's embeddings in pgvector (design.md §5, §6 step 3).

Two methods, chosen by `dense.search` in config.yaml:

- `exact` (default): Postgres compares the question vector with every stored vector of the
  strategy and keeps the k closest by cosine distance. No index is used.
- `hnsw` (experiment step 2b): the approximate HNSW index of that strategy
  (sql/003_hnsw_index.sql), with `dense.hnsw.ef_search` and `dense.hnsw.iterative_scan`.
  HNSW applies filters after its search, so a filtered query can return fewer than k rows
  unless iterative scan is on; the experiment measures this.

Filters are the same mask BM25 uses (`chunk_mask`), sent as the list of allowed chunk IDs,
so every list ranks the same candidates.
"""

from typing import Any

import numpy as np

from securebot.retrieve.filters import chunk_mask
from securebot.types import Chunk

SEARCH_METHODS = ("exact", "hnsw")
ITERATIVE_SCAN = ("off", "relaxed_order", "strict_order")


def _exact_sql(chunk_ids) -> str:
    # the join and the tie-break on chunk_id keep the planner off any HNSW index
    sql = ("SELECT e.chunk_id, 1 - (e.embedding <=> %(vec)s) AS sim"
           " FROM chunk_embeddings e JOIN chunks c ON c.chunk_id = e.chunk_id"
           " WHERE c.strategy = %(strategy)s AND e.model = %(model)s"
           " AND e.with_prefix = %(with_prefix)s")
    if chunk_ids is not None:
        sql += " AND e.chunk_id = ANY(%(ids)s)"
    return sql + " ORDER BY e.embedding <=> %(vec)s, e.chunk_id LIMIT %(k)s"


def _hnsw_sql(chunk_ids) -> str:
    # the WHERE clause repeats the partial index predicate, so the planner can use it;
    # ordering by distance alone is what the index serves
    sql = ("SELECT e.chunk_id, 1 - (e.embedding <=> %(vec)s) AS sim FROM chunk_embeddings e"
           " WHERE e.model = %(model)s AND NOT e.with_prefix AND e.chunk_id LIKE %(prefix)s")
    if chunk_ids is not None:
        sql += " AND e.chunk_id = ANY(%(ids)s)"
    return sql + " ORDER BY e.embedding <=> %(vec)s LIMIT %(k)s"


def _params(vec, strategy, model, k, chunk_ids, with_prefix) -> dict:
    return {"vec": vec, "strategy": strategy, "model": model, "k": k, "ids": chunk_ids,
            "with_prefix": with_prefix, "prefix": f"{strategy}-%"}


def set_hnsw_options(conn: Any, hnsw: dict) -> None:
    """Session settings for HNSW queries on this connection."""
    if hnsw["iterative_scan"] not in ITERATIVE_SCAN:
        raise ValueError(f"dense.hnsw.iterative_scan must be one of {ITERATIVE_SCAN}")
    # enable_seqscan off: with a few thousand rows the planner may prefer a full scan,
    # which would quietly turn the HNSW experiment back into exact search
    conn.execute("SELECT set_config('hnsw.ef_search', %s, false),"
                 " set_config('hnsw.iterative_scan', %s, false),"
                 " set_config('enable_seqscan', 'off', false)",
                 (str(int(hnsw["ef_search"])), hnsw["iterative_scan"]))


def dense_search(conn: Any, vec: np.ndarray, strategy: str, model: str, k: int,
                 chunk_ids: list[str] | None = None, with_prefix: bool = False,
                 search: str = "exact") -> list[tuple[str, float]]:
    """(chunk_id, cosine similarity), best first, at most k. `chunk_ids` limits the search
    (None = every chunk of the strategy). For `hnsw`, call `set_hnsw_options` first."""
    if search == "exact":
        sql = _exact_sql(chunk_ids)
    elif search == "hnsw":
        if with_prefix:
            raise ValueError("the HNSW indexes cover embeddings without prefix only")
        sql = _hnsw_sql(chunk_ids)
    else:
        raise ValueError(f"dense.search must be one of {SEARCH_METHODS}")
    rows = conn.execute(sql, _params(vec, strategy, model, k, chunk_ids, with_prefix)).fetchall()
    return [(cid, float(sim)) for cid, sim in rows]


def query_plan(conn: Any, strategy: str, model: str, search: str, dims: int = 768,
               chunk_ids: list[str] | None = None) -> str:
    """EXPLAIN text of the query `dense_search` would run (to check which index it uses)."""
    sql = _exact_sql(chunk_ids) if search == "exact" else _hnsw_sql(chunk_ids)
    vec = np.full(dims, 1 / np.sqrt(dims), dtype=np.float32)
    rows = conn.execute("EXPLAIN " + sql, _params(vec, strategy, model, 50, chunk_ids, False))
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

    def search(self, question: str, k: int,
               filters: dict | None = None) -> list[tuple[Chunk, float]]:
        """Top k chunks for the question. `filters` are already resolved (resolve_filters)."""
        mask = chunk_mask(self.chunks, filters)
        ids = None if mask is None else [c.chunk_id for c, keep in zip(self.chunks, mask) if keep]
        if ids == []:
            return []
        vec = self.embedder.embed_query(question)
        hits = dense_search(self.conn, vec, self.strategy, self.model, k, ids,
                            search=self.search_method)
        return [(self.by_id[cid], sim) for cid, sim in hits]
