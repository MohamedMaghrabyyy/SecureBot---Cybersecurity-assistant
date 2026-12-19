"""Dense search: exact kNN over one chunking strategy's embeddings in pgvector (design.md §5,
§6 step 3).

Exact means no ANN index: Postgres compares the question vector with every stored vector of
the strategy (a few thousand) and keeps the k closest by cosine distance. Filters are the
same mask BM25 uses (`chunk_mask`), sent as the list of allowed chunk IDs, so both lists
rank exactly the same candidates.
"""

from typing import Any

import numpy as np

from securebot.retrieve.filters import chunk_mask
from securebot.types import Chunk


def dense_search(conn: Any, vec: np.ndarray, strategy: str, model: str, k: int,
                 chunk_ids: list[str] | None = None,
                 with_prefix: bool = False) -> list[tuple[str, float]]:
    """(chunk_id, cosine similarity), best first, at most k. `chunk_ids` limits the search
    (None = every chunk of the strategy)."""
    sql = ("SELECT e.chunk_id, 1 - (e.embedding <=> %s) AS sim"
           " FROM chunk_embeddings e JOIN chunks c ON c.chunk_id = e.chunk_id"
           " WHERE c.strategy = %s AND e.model = %s AND e.with_prefix = %s")
    params: list = [vec, strategy, model, with_prefix]
    if chunk_ids is not None:
        sql += " AND e.chunk_id = ANY(%s)"
        params.append(chunk_ids)
    sql += " ORDER BY e.embedding <=> %s, e.chunk_id LIMIT %s"
    params += [vec, k]
    return [(cid, float(sim)) for cid, sim in conn.execute(sql, params).fetchall()]


class DenseRetriever:
    """Embeds the question (with the model's instruction) and searches one strategy."""

    def __init__(self, chunks: list[Chunk], cfg: dict, embedder: Any, conn: Any):
        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        self.strategy = chunks[0].strategy if chunks else None
        self.model = cfg["models"]["embedding"]
        self.embedder = embedder
        self.conn = conn

    def search(self, question: str, k: int,
               filters: dict | None = None) -> list[tuple[Chunk, float]]:
        """Top k chunks for the question. `filters` are already resolved (resolve_filters)."""
        mask = chunk_mask(self.chunks, filters)
        ids = None if mask is None else [c.chunk_id for c, keep in zip(self.chunks, mask) if keep]
        if ids == []:
            return []
        vec = self.embedder.embed_query(question)
        hits = dense_search(self.conn, vec, self.strategy, self.model, k, ids)
        return [(self.by_id[cid], sim) for cid, sim in hits]
