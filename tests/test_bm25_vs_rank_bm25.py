"""Our BM25 against rank_bm25 (a test oracle only, never used by the pipeline).

rank_bm25's BM25Okapi uses idf = ln((N - n + 0.5) / (n + 0.5)) with a floor for negative
values; ours uses the never-negative ln(... + 1) from design.md §6. So the oracle below is
BM25Okapi with only its idf swapped for ours: it checks everything else (tf saturation,
length normalization, k1, b, repeated query terms) against the library's own code.
"""

import math

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from securebot.index.bm25 import BM25
from securebot.index.tokenizer import tokenize_security

K1, B = 1.2, 0.75

TOY = [
    "Use Argon2id for password storage with a unique salt per password.",
    "bcrypt is acceptable for legacy password hashing; prefer Argon2id.",
    "Set the X-Frame-Options header to DENY to prevent clickjacking.",
    "Content-Security-Policy frame-ancestors replaces X-Frame-Options.",
    "Use parameterized queries to prevent SQL injection.",
    "Stored procedures can still be vulnerable to SQL injection.",
    "Escape all user input before placing it in HTML.",
    "Set HttpOnly and Secure on session cookies.",
    "The __Host- prefix locks a cookie to one host over HTTPS.",
    "Rotate the session ID after login to prevent session fixation.",
    "Validate redirects against an allow list.",
    "Never deserialize untrusted data with Java native serialization.",
    "Disable XML external entities to prevent XXE.",
    "Use TLS 1.2 or later; disable TLS 1.0 and 1.1.",
    "Store secrets in a secrets manager, not in source code.",
    "Pin GitHub Actions to a full commit SHA.",
    "Minimize GITHUB_TOKEN permissions in workflows.",
    "Rate limit login attempts to slow credential stuffing.",
    "Use a CSRF token for state-changing requests.",
    "Run containers as a non-root user.",
]
DOCS = [tokenize_security(t) for t in TOY]


class Oracle(BM25Okapi):
    def _calc_idf(self, nd):
        for word, n in nd.items():
            self.idf[word] = math.log((self.corpus_size - n + 0.5) / (n + 0.5) + 1)


@pytest.mark.parametrize("query", [
    "argon2id password storage",
    "x-frame-options clickjacking",
    "sql injection sql",              # repeated term counts twice
    "session cookie httponly secure",
    "__host- cookie prefix",
    "nothing matches zzz",
])
def test_scores_match_rank_bm25(query):
    q = tokenize_security(query)
    ours = BM25(DOCS, k1=K1, b=B).scores(q)
    oracle = np.array(Oracle(DOCS, k1=K1, b=B).get_scores(q))
    assert np.allclose(ours, oracle, atol=1e-6, rtol=0)


def test_idf_formula_by_hand():
    bm25 = BM25(DOCS, k1=K1, b=B)
    n = sum("injection" in d for d in DOCS)
    assert n == 2
    assert bm25.idf("injection") == pytest.approx(math.log((20 - 2 + 0.5) / (2 + 0.5) + 1))
    assert bm25.idf("not-in-corpus") == 0.0


def test_search_order_k_and_mask():
    bm25 = BM25(DOCS, k1=K1, b=B)
    hits = bm25.search(tokenize_security("sql injection"), k=5)
    assert [i for i, _ in hits] == [4, 5] or [i for i, _ in hits] == [5, 4]
    assert all(s > 0 for _, s in hits)                      # zero scores never returned
    assert hits == sorted(hits, key=lambda h: -h[1])
    mask = np.ones(len(DOCS), dtype=bool)
    mask[4] = False
    assert [i for i, _ in bm25.search(tokenize_security("sql injection"), 5, mask)] == [5]
    assert len(bm25.search(tokenize_security("password"), k=1)) == 1


def test_ties_are_ordered_by_index():
    bm25 = BM25([["a"], ["a"], ["b"]], k1=K1, b=B)
    assert [i for i, _ in bm25.search(["a"], 3)] == [0, 1]


def test_empty_corpus_is_an_error():
    with pytest.raises(ValueError):
        BM25([], k1=K1, b=B)
