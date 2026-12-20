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


def test_a_filter_cuts_the_top_k_and_never_refills(conn):
    """Search, then cut (M3 acceptance, changed 2026-12-20): the top k of the whole strategy
    are found first, forbidden chunks are dropped, nothing replaces them."""
    r = DenseRetriever(conn.chunks, {"models": {"embedding": MODEL}}, FakeEmbedder(), conn)
    first, second = conn.chunks[0].sheet_id, conn.chunks[3].sheet_id   # ranks 1-3 and 4-5
    assert [c.chunk_id for c, _ in r.search("q", 3, {"sheet_ids": [first]})] == \
        [x.chunk_id for x in conn.chunks[:3]]
    assert r.search("q", 3, {"sheet_ids": [second]}) == []      # its chunks rank 4-5: cut, no refill
    assert [c.chunk_id for c, _ in r.search("q", 4, {"sheet_ids": [second]})] == \
        [conn.chunks[3].chunk_id]                               # at most k, only allowed ones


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


# ---- search method switch: exact vs HNSW (step 2b) ---------------------------------------

def test_unknown_methods_and_options_are_refused():
    with pytest.raises(ValueError, match="dense.search"):
        dense_search(None, unit(1.0), "structure", MODEL, 5, search="ann")
    with pytest.raises(ValueError, match="prefix"):
        dense_search(None, unit(1.0), "structure", MODEL, 5, with_prefix=True, search="hnsw")
    with pytest.raises(ValueError, match="dense.search"):
        DenseRetriever([], {"models": {"embedding": MODEL}, "dense": {"search": "ann"}},
                       FakeEmbedder(), None)


def test_exact_search_never_uses_an_hnsw_index(conn):
    from securebot.retrieve.dense import query_plan
    for strategy in ("fixed", "overlap", "structure", "hier_child"):
        assert "hnsw" not in query_plan(conn, strategy, "BAAI/bge-base-en-v1.5", "exact").lower()


@pytest.fixture
def hnsw_conn(conn):
    """A temporary partial HNSW index over this test's rows (rolled back with them)."""
    import psycopg
    conn.execute("SET LOCAL lock_timeout = '5s'")
    try:
        conn.execute(f"CREATE INDEX test_hnsw_structure ON chunk_embeddings USING hnsw"
                     f" (embedding vector_cosine_ops) WHERE model = '{MODEL}'"
                     f" AND NOT with_prefix AND chunk_id LIKE 'structure-%'")
    except psycopg.errors.LockNotAvailable:
        pytest.skip("chunk_embeddings is busy (an embedding run is writing); try again later")
    return conn


def test_hnsw_query_uses_the_index_and_finds_the_same_neighbours(hnsw_conn):
    from securebot.retrieve.dense import query_plan, set_hnsw_options
    set_hnsw_options(hnsw_conn, {"ef_search": 40})
    assert "test_hnsw_structure" in query_plan(hnsw_conn, "structure", MODEL, "hnsw")
    exact = dense_search(hnsw_conn, unit(1.0, 0.0), "structure", MODEL, 5)
    approx = dense_search(hnsw_conn, unit(1.0, 0.0), "structure", MODEL, 5, search="hnsw")
    assert [c for c, _ in approx] == [c for c, _ in exact]     # 5 vectors: HNSW is exact here
    assert [s for _, s in approx] == pytest.approx([s for _, s in exact], abs=1e-5)


def test_hnsw_retriever_sets_its_options_and_checks_the_index(hnsw_conn):
    cfg = {"models": {"embedding": MODEL},
           "dense": {"search": "hnsw", "hnsw": {"ef_search": 64}}}
    r = DenseRetriever(hnsw_conn.chunks, cfg, FakeEmbedder(), hnsw_conn)
    assert hnsw_conn.execute("SHOW hnsw.ef_search").fetchone()[0] == "64"
    assert hnsw_conn.execute("SHOW hnsw.iterative_scan").fetchone()[0] == "off"   # search, then cut
    assert len(r.search("q", 3)) == 3
    cfg["models"]["embedding"] = "__no_index_model__"
    with pytest.raises(RuntimeError, match="no HNSW index"):
        DenseRetriever(hnsw_conn.chunks, cfg, FakeEmbedder(), hnsw_conn)
