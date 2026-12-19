"""Hand-written BM25 over an in-memory inverted index (design.md §6). No BM25 library.

score(d, q) = sum over query tokens t of
    idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))
idf(t) = ln((N - n_t + 0.5) / (n_t + 0.5) + 1)       # never negative

A query token that appears twice counts twice, as in rank_bm25.
"""

import math
from collections import Counter

import numpy as np


class BM25:
    def __init__(self, docs: list[list[str]], k1: float, b: float):
        if not docs:
            raise ValueError("BM25 needs at least one document")
        self.k1, self.b = k1, b
        self.n_docs = len(docs)
        self.doc_len = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = float(self.doc_len.mean()) or 1.0
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for i, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                ids, tfs = postings.setdefault(term, ([], []))
                ids.append(i)
                tfs.append(tf)
        # term -> (doc indices, term frequencies, idf)
        self.index = {
            term: (np.array(ids), np.array(tfs, dtype=float), self._idf(len(ids)))
            for term, (ids, tfs) in postings.items()
        }
        self._norm = k1 * (1 - b + b * self.doc_len / self.avgdl)

    def _idf(self, n_t: int) -> float:
        return math.log((self.n_docs - n_t + 0.5) / (n_t + 0.5) + 1)

    def idf(self, term: str) -> float:
        return self.index[term][2] if term in self.index else 0.0

    def scores(self, tokens: list[str]) -> np.ndarray:
        """BM25 score of every document for the query tokens."""
        out = np.zeros(self.n_docs)
        for term in tokens:
            if term not in self.index:
                continue
            ids, tfs, idf = self.index[term]
            out[ids] += idf * tfs * (self.k1 + 1) / (tfs + self._norm[ids])
        return out

    def search(self, tokens: list[str], k: int,
               mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        """Top k (doc index, score), best first; only documents with a score above 0.
        `mask` (bool per document) applies metadata filters before ranking."""
        s = self.scores(tokens)
        if mask is not None:
            s = np.where(mask, s, 0.0)
        hits = np.flatnonzero(s > 0)
        order = hits[np.lexsort((hits, -s[hits]))]  # score desc, then index asc: deterministic
        return [(int(i), float(s[i])) for i in order[:k]]
