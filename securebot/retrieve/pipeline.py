"""The retrieval pipeline (design.md §6), as far as it is built.

Built: `retriever: bm25` (M2) and `retriever: dense` (M3, exact kNN in pgvector); no
reranker, no query transform. Hybrid, the reranker and the transforms arrive in M3-M5;
asking for them now raises instead of quietly running something else.

Ranked results are hierarchical *children* for chunking D; context assembly turns them into
parents (`self.parents`).
"""

from securebot import tracing
from securebot.index import db
from securebot.retrieve.dense import DenseRetriever
from securebot.retrieve.filters import resolve_filters
from securebot.retrieve.keyword import KeywordRetriever
from securebot.types import Candidate, Chunk

SEARCH_STRATEGY = {"fixed": "fixed", "overlap": "overlap", "structure": "structure",
                   "hierarchical": "hier_child"}


class Retriever:
    def __init__(self, cfg: dict, chunks: list[Chunk], parents: list[Chunk] | None = None,
                 dense=None):
        """`dense` searches embeddings (a DenseRetriever; a fake in tests); required for
        `retriever: dense`."""
        if cfg["retriever"] not in ("bm25", "dense"):
            raise NotImplementedError(f"retriever {cfg['retriever']!r} arrives later in M3")
        if cfg["rerank"]["enabled"]:
            raise NotImplementedError("the reranker arrives in M4; set rerank.enabled: false")
        if cfg["query_transform"] != "none":
            raise NotImplementedError("query transforms arrive in M5; set query_transform: none")
        if cfg["retriever"] == "dense" and dense is None:
            raise ValueError("retriever: dense needs a dense searcher (use Retriever.from_db)")
        self.cfg = cfg
        self.keyword = KeywordRetriever(chunks, cfg) if cfg["retriever"] == "bm25" else None
        self.dense = dense
        self.parents = {p.chunk_id: p for p in parents or []}

    @classmethod
    def from_db(cls, cfg: dict, conn) -> "Retriever":
        chunking = cfg["chunking"]
        chunks = db.load_chunks(conn, SEARCH_STRATEGY[chunking])
        if not chunks:
            raise RuntimeError(f"no chunks for {chunking!r}: run `securebot index` first")
        parents = db.load_chunks(conn, "hier_parent") if chunking == "hierarchical" else None
        dense = None
        if cfg["retriever"] == "dense":
            from securebot.index.embed import Embedder
            kind = SEARCH_STRATEGY[chunking]
            n, embedded = db.count_embeddings(conn, cfg["models"]["embedding"]).get(kind, (0, 0))
            if embedded != n:  # a partial index would silently leave chunks out of the search
                raise RuntimeError(f"{kind}: {embedded} of {n} chunks embedded;"
                                   " run `securebot index --no-chunks` first")
            dense = DenseRetriever(chunks, cfg, Embedder(cfg), conn)
        return cls(cfg, chunks, parents, dense)

    def retrieve(self, question: str, filters: dict | None = None) -> list[Candidate]:
        """Ranked candidates, best first, at most candidates_per_list. The auto-filter is
        added here (resolve_filters is idempotent, so passing resolved filters is fine)."""
        k = self.cfg["candidates_per_list"]
        resolved = resolve_filters(question, filters, self.cfg)
        if self.cfg["retriever"] == "dense":
            name, attrs, searcher = "dense", {"search": "exact"}, self.dense
        else:
            name, attrs = "bm25", {"tokenizer": self.cfg["bm25"]["tokenizer"]}
            searcher = self.keyword
        with tracing.span(name, k=k, filters=resolved, **attrs) as s:
            hits = searcher.search(question, k, resolved)
            s.update(output=[[c.chunk_id, round(score, 4)] for c, score in hits])
        return [Candidate(chunk=c, scores={name: score, f"{name}_rank": rank})
                for rank, (c, score) in enumerate(hits, 1)]
