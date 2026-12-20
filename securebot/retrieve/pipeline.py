"""The retrieval pipeline (design.md §6), as far as it is built.

Built: `retriever: bm25` (M2), `dense` (M3) and `hybrid` (M3: both lists fused with RRF, top
`fusion_top_n` kept), the reranker when `rerank.enabled` (M4) and query transforms (M5,
`query_transform`): every query string gets its own BM25 and dense list, a HyDE passage
replaces the question on the dense side only, and all lists are fused with RRF. The
auto-filter and the reranker always use the user's original question.

Ranked results are hierarchical *children* for chunking D; context assembly turns them into
parents (`self.parents`).
"""

import time

from securebot import tracing
from securebot.index import db
from securebot.retrieve.dense import DenseRetriever
from securebot.retrieve.filters import resolve_filters
from securebot.retrieve.fusion import rrf
from securebot.retrieve.keyword import KeywordRetriever
from securebot.retrieve.rerank import make_reranker
from securebot.transform import Transformer
from securebot.types import Candidate, Chunk

def _ms(a: float, b: float) -> int:
    return round((b - a) * 1000)


SEARCH_STRATEGY = {"fixed": "fixed", "overlap": "overlap", "structure": "structure",
                   "hierarchical": "hier_child"}


class Retriever:
    def __init__(self, cfg: dict, chunks: list[Chunk], parents: list[Chunk] | None = None,
                 dense=None, reranker=None, transformer=None):
        """`dense` searches embeddings (a DenseRetriever; a fake in tests); required for
        `retriever: dense` and `hybrid`. `reranker` reorders the candidates when
        `rerank.enabled` (built from config when not given; a fake in tests). `transformer`
        turns the question into query strings (built from config when not given)."""
        if cfg["retriever"] not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"unknown retriever {cfg['retriever']!r}")
        if cfg["query_transform"] == "hyde" and cfg["retriever"] == "bm25":
            raise ValueError("query_transform: hyde feeds dense search only; use dense or hybrid")
        if cfg["retriever"] in ("dense", "hybrid") and dense is None:
            raise ValueError(f"retriever: {cfg['retriever']} needs a dense searcher"
                             " (use Retriever.from_db)")
        self.cfg = cfg
        self.keyword = KeywordRetriever(chunks, cfg) if cfg["retriever"] != "dense" else None
        self.dense = dense
        self.reranker = (reranker or make_reranker(cfg)) if cfg["rerank"]["enabled"] else None
        self.parents = {p.chunk_id: p for p in parents or []}
        self.transformer = transformer or Transformer(cfg)
        self.last_transform = None  # the TransformResult of the latest question (for the eval)
        self.last_timings: dict[str, int] = {}  # ms per stage of the latest question

    @classmethod
    def from_db(cls, cfg: dict, conn) -> "Retriever":
        chunking = cfg["chunking"]
        chunks = db.load_chunks(conn, SEARCH_STRATEGY[chunking])
        if not chunks:
            raise RuntimeError(f"no chunks for {chunking!r}: run `securebot index` first")
        parents = db.load_chunks(conn, "hier_parent") if chunking == "hierarchical" else None
        dense = None
        if cfg["retriever"] in ("dense", "hybrid"):
            from securebot.index.embed import Embedder
            kind = SEARCH_STRATEGY[chunking]
            n, embedded = db.count_embeddings(conn, cfg["models"]["embedding"]).get(kind, (0, 0))
            if embedded != n:  # a partial index would silently leave chunks out of the search
                raise RuntimeError(f"{kind}: {embedded} of {n} chunks embedded;"
                                   " run `securebot index --no-chunks` first")
            embedder = Embedder(cfg)
            embedder.warm_up()  # load before any question is timed, as a server would
            dense = DenseRetriever(chunks, cfg, embedder, conn)
        reranker = None
        if cfg["rerank"]["enabled"]:
            reranker = make_reranker(cfg)
            reranker.warm_up()  # load before any question is timed
        return cls(cfg, chunks, parents, dense, reranker)

    def retrieve(self, question: str, filters: dict | None = None) -> list[Candidate]:
        """Ranked candidates, best first: at most candidates_per_list for one retriever,
        fusion_top_n for hybrid; reranked when the reranker is on. The auto-filter is added
        here (resolve_filters is idempotent, so passing resolved filters is fine)."""
        k = self.cfg["candidates_per_list"]
        resolved = resolve_filters(question, filters, self.cfg)
        t0 = time.perf_counter()
        tr = self.last_transform = self.transformer.transform(question)
        t1 = time.perf_counter()
        lists = {}
        for i, q in enumerate(tr.query_strings):
            tag = "" if i == 0 else f"@{i + 1}"  # list names: bm25, bm25@2, ... (expand)
            if self.keyword is not None:
                lists["bm25" + tag] = self._search("bm25", self.keyword, q, k, resolved,
                                                   tokenizer=self.cfg["bm25"]["tokenizer"])
            if self.dense is not None and tr.hyde_passage is None:
                lists["dense" + tag] = self._search(
                    "dense", self.dense, q, k, resolved,
                    search=getattr(self.dense, "search_method", "exact"))
        if self.dense is not None and tr.hyde_passage is not None:
            lists["dense"] = self._search("dense", self.dense, tr.hyde_passage, k, resolved,
                                          search=getattr(self.dense, "search_method", "exact"),
                                          passage=True)
        if len(lists) == 1:
            (name, hits), = lists.items()
            cands = [Candidate(chunk=c, scores={name: score, f"{name}_rank": rank})
                     for rank, (c, score) in enumerate(hits, 1)]
        else:
            cands = self._fuse(lists)
        t2 = time.perf_counter()
        self.last_timings = {"transform": _ms(t0, t1), "retrieve": _ms(t1, t2), "rerank": 0}
        if self.reranker is None:
            return cands
        with tracing.span("rerank", model=self.reranker.model_name,
                          top_n=self.reranker.top_n) as s:
            # always the user's original question (design §6 step 5)
            cands = self.reranker.rerank(question, cands)
            s.update(output=[[c.chunk.chunk_id, round(c.scores.get("rerank", 0.0), 4)]
                             for c in cands[:self.reranker.top_n]])
        self.last_timings["rerank"] = _ms(t2, time.perf_counter())
        return cands

    def _search(self, name: str, searcher, question: str, k: int, filters,
                passage: bool = False, **attrs):
        with tracing.span(name, k=k, filters=filters, query=question, **attrs) as s:
            hits = (searcher.search(question, k, filters, passage=True) if passage
                    else searcher.search(question, k, filters))
            s.update(output=[[c.chunk_id, round(score, 4)] for c, score in hits])
        return hits

    def _fuse(self, lists: dict) -> list[Candidate]:
        """RRF over the BM25 and dense lists; each candidate keeps its per-list scores."""
        top_n, rrf_k = self.cfg["fusion_top_n"], self.cfg["rrf_k"]
        scores: dict[str, dict] = {}
        chunks: dict[str, Chunk] = {}
        for name, hits in lists.items():
            for rank, (c, score) in enumerate(hits, 1):
                chunks[c.chunk_id] = c
                scores.setdefault(c.chunk_id, {}).update({name: score, f"{name}_rank": rank})
        with tracing.span("fusion", method="rrf", k=rrf_k, top_n=top_n) as s:
            fused = rrf([[c.chunk_id for c, _ in hits] for hits in lists.values()], rrf_k)[:top_n]
            s.update(output=[[cid, round(score, 5)] for cid, score in fused])
        return [Candidate(chunk=chunks[cid], scores={**scores[cid], "rrf": score, "rrf_rank": rank})
                for rank, (cid, score) in enumerate(fused, 1)]
