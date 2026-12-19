"""dense_search against Postgres with made-up vectors under a test model name (rolled back:
nothing stays). Skipped when the database is down."""

import numpy as np
import pytest

from securebot.retrieve.dense import DenseRetriever, dense_search

MODEL = "__test_dense__"


def unit(*xs):
    v = np.zeros(768, dtype=np.float32)
    v[:len(xs)] = xs
    return v / np.linalg.norm(v)


@pytest.fixture
def conn():
    import psycopg

    from securebot.index import db
    try:
        c = db.connect()
    except (psycopg.OperationalError, RuntimeError):
        pytest.skip("Postgres not reachable (docker compose up -d)")
    every = db.load_chunks(c, "structure")
    by_sheet: dict = {}
    for x in every:
        by_sheet.setdefault(x.sheet_id, []).append(x)
    big = [cs for cs in by_sheet.values() if len(cs) >= 3][:2]
    chunks = big[0][:3] + big[1][:2] if len(big) == 2 else []   # two sheets, for filters
    if len(chunks) < 5:
        c.close()
        pytest.skip("no structure chunks: run `securebot index` first")
    # chunk i points mostly along axis 0, less so as i grows
    vecs = [unit(1.0, 0.3 * i) for i in range(5)]
    db.upsert_embeddings(c, [x.chunk_id for x in chunks], vecs, MODEL)
    c.chunks = chunks
    yield c
    c.rollback()
    c.close()


def test_exact_order_and_similarity(conn):
    hits = dense_search(conn, unit(1.0, 0.0), "structure", MODEL, k=5)
    assert [cid for cid, _ in hits] == [x.chunk_id for x in conn.chunks]
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)
    assert all(a[1] >= b[1] for a, b in zip(hits, hits[1:]))


def test_filter_still_returns_k_rows(conn):
    allowed = [x.chunk_id for x in conn.chunks[1:]]           # the best chunk is filtered out
    hits = dense_search(conn, unit(1.0, 0.0), "structure", MODEL, k=3, chunk_ids=allowed)
    assert [cid for cid, _ in hits] == allowed[:3]           # exact search: always k rows


def test_other_models_and_strategies_are_not_searched(conn):
    assert dense_search(conn, unit(1.0), "fixed", MODEL, k=5) == []
    assert len(dense_search(conn, unit(1.0), "structure", MODEL, k=50)) == 5


class FakeEmbedder:
    def __init__(self):
        self.questions = []

    def embed_query(self, q):
        self.questions.append(q)
        return unit(1.0, 0.0)


def test_retriever_maps_hits_to_chunks_and_applies_the_mask(conn):
    emb = FakeEmbedder()
    r = DenseRetriever(conn.chunks, {"models": {"embedding": MODEL}}, emb, conn)
    hits = r.search("q", 2)
    assert [c.chunk_id for c, _ in hits] == [x.chunk_id for x in conn.chunks[:2]]
    assert emb.questions == ["q"]
    other = conn.chunks[0].sheet_id
    keep = [x for x in conn.chunks if x.sheet_id != other]
    hits = r.search("q", 5, {"sheet_ids": sorted({x.sheet_id for x in keep})})
    assert {c.chunk_id for c, _ in hits} == {x.chunk_id for x in keep}


def test_a_filter_that_keeps_nothing_returns_nothing_without_embedding(conn):
    emb = FakeEmbedder()
    r = DenseRetriever(conn.chunks, {"models": {"embedding": MODEL}}, emb, conn)
    assert r.search("q", 5, {"sheet_ids": ["No_Such_Sheet"]}) == []
    assert emb.questions == []
