"""The retrieval pipeline (design.md §6), as far as it is built.

M2 has BM25 only: `retriever: bm25`, no reranker, no query transform. Dense, hybrid, the
reranker and the transforms arrive in M3-M5; asking for them now raises instead of quietly
running something else.

Ranked results are hierarchical *children* for chunking D; context assembly turns them into
parents (`self.parents`).
"""

from securebot import tracing
from securebot.index import db
from securebot.retrieve.filters import resolve_filters
from securebot.retrieve.keyword import KeywordRetriever
from securebot.types import Candidate, Chunk

SEARCH_STRATEGY = {"fixed": "fixed", "overlap": "overlap", "structure": "structure",
                   "hierarchical": "hier_child"}


class Retriever:
    def __init__(self, cfg: dict, chunks: list[Chunk], parents: list[Chunk] | None = None):
        if cfg["retriever"] != "bm25":
            raise NotImplementedError(f"retriever {cfg['retriever']!r} arrives in M3; M2 has bm25")
        if cfg["rerank"]["enabled"]:
            raise NotImplementedError("the reranker arrives in M4; set rerank.enabled: false")
        if cfg["query_transform"] != "none":
            raise NotImplementedError("query transforms arrive in M5; set query_transform: none")
        self.cfg = cfg
        self.keyword = KeywordRetriever(chunks, cfg)
        self.parents = {p.chunk_id: p for p in parents or []}

    @classmethod
    def from_db(cls, cfg: dict, conn) -> "Retriever":
        chunking = cfg["chunking"]
        chunks = db.load_chunks(conn, SEARCH_STRATEGY[chunking])
        if not chunks:
            raise RuntimeError(f"no chunks for {chunking!r}: run `securebot index` first")
        parents = db.load_chunks(conn, "hier_parent") if chunking == "hierarchical" else None
        return cls(cfg, chunks, parents)

    def retrieve(self, question: str, filters: dict | None = None) -> list[Candidate]:
        """Ranked candidates, best first, at most candidates_per_list. The auto-filter is
        added here (resolve_filters is idempotent, so passing resolved filters is fine)."""
        k = self.cfg["candidates_per_list"]
        resolved = resolve_filters(question, filters, self.cfg)
        with tracing.span("bm25", k=k, tokenizer=self.cfg["bm25"]["tokenizer"],
                          filters=resolved) as s:
            hits = self.keyword.search(question, k, resolved)
            s.update(output=[[c.chunk_id, round(score, 4)] for c, score in hits])
        cands = [Candidate(chunk=c, scores={"bm25": score, "bm25_rank": rank})
                 for rank, (c, score) in enumerate(hits, 1)]
        return cands
