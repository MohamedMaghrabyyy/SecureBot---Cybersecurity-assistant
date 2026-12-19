"""Keyword search: BM25 over one chunking strategy's chunks (design.md §6, step 2)."""

from securebot.index.bm25 import BM25
from securebot.index.tokenizer import get_tokenizer
from securebot.retrieve.filters import chunk_mask
from securebot.types import Chunk


class KeywordRetriever:
    def __init__(self, chunks: list[Chunk], cfg: dict):
        p = cfg["bm25"]
        self.chunks = chunks
        self.tokenize = get_tokenizer(p["tokenizer"])
        # the contextual prefix experiment was dropped: BM25 indexes the chunk text only
        self.bm25 = BM25([self.tokenize(c.text) for c in chunks], k1=p["k1"], b=p["b"])

    def search(self, question: str, k: int,
               filters: dict | None = None) -> list[tuple[Chunk, float]]:
        """Top k chunks for the question. `filters` are already resolved (resolve_filters),
        so the auto-filter is applied by the caller, not here."""
        mask = chunk_mask(self.chunks, filters)
        hits = self.bm25.search(self.tokenize(question), k, mask=mask)
        return [(self.chunks[i], s) for i, s in hits]
