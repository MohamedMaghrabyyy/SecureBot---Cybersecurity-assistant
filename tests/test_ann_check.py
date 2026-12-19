"""ann_check: summary maths by hand, and one real comparison on a temporary HNSW index over
made-up vectors (rolled back; skipped when the database is down or busy)."""

import numpy as np
import pytest

from securebot.eval.ann_check import ann_check, summarize

MODEL = "__test_ann__"


def q(strategy="structure", setting="s", filt="none", **kw):
    base = {"strategy": strategy, "setting": setting, "filter": filt, "question_id": "d1",
            "exact_rows": 50, "hnsw_rows": 50, "overlap@k": 1.0, "overlap@10": 1.0,
            "same_order@10": True, "exact_ms": 10.0, "hnsw_ms": 2.0}
    return {**base, **kw}


def test_summary_by_hand():
    rows = [q(), q(**{"overlap@k": 0.9, "hnsw_rows": 45, "same_order@10": False,
                      "exact_ms": 20.0, "hnsw_ms": 4.0}),
            q(filt="auto")]
    s = {g["filter"]: g for g in summarize(rows)}
    none = s["none"]
    assert none["queries"] == 2
    assert none["overlap@k"] == pytest.approx(0.95) and none["min_overlap@k"] == 0.9
    assert none["same_order@10"] == 0.5 and none["short_results"] == 1
    assert none["min_hnsw_rows"] == 45
    assert none["exact_ms_mean"] == 15.0 and none["hnsw_ms_mean"] == 3.0
    assert s["auto"]["queries"] == 1


def unit(*xs):
    v = np.zeros(768, dtype=np.float32)
    v[:len(xs)] = xs
    return v / np.linalg.norm(v)


@pytest.fixture
def setup():
    import psycopg

    from securebot.index import db
    try:
        conn = db.connect()
    except (psycopg.OperationalError, RuntimeError):
        pytest.skip("Postgres not reachable (docker compose up -d)")
    chunks = db.load_chunks(conn, "structure")[:20]
    if len(chunks) < 20:
        conn.close()
        pytest.skip("no structure chunks: run `securebot index` first")
    rng = np.random.default_rng(0)
    vecs = [unit(*rng.normal(size=8)) for _ in chunks]
    db.upsert_embeddings(conn, [c.chunk_id for c in chunks], vecs, MODEL)
    conn.execute("SET LOCAL lock_timeout = '5s'")
    try:
        conn.execute(f"CREATE INDEX test_hnsw_ann ON chunk_embeddings USING hnsw"
                     f" (embedding vector_cosine_ops) WHERE model = '{MODEL}'"
                     f" AND NOT with_prefix AND chunk_id LIKE 'structure-%'")
    except psycopg.errors.LockNotAvailable:
        conn.rollback()
        conn.close()
        pytest.skip("chunk_embeddings is busy (an embedding run is writing); try again later")
    yield conn, chunks
    conn.rollback()
    conn.close()


def test_real_comparison_on_a_small_index(setup):
    conn, chunks = setup
    rows = [{"id": "d1", "question": "how to store passwords"},
            {"id": "d2", "question": "csrf in Django"}]
    embed = lambda text: unit(1.0, 0.5, -0.2) if "password" in text else unit(-0.3, 1.0)
    settings = [{"ef_search": 40, "iterative_scan": "off"},
                {"ef_search": 100, "iterative_scan": "relaxed_order"}]
    out = ann_check(conn, embed, rows, {"structure": chunks}, MODEL, settings, k=10,
                    cfg={"auto_framework_filter": True}, filter_modes=("none",))
    assert len(out["per_query"]) == 2 * 2                    # 2 questions x 2 settings
    for r in out["per_query"]:
        assert r["exact_rows"] == 10 and 0.0 <= r["overlap@k"] <= 1.0
        assert r["exact_ms"] > 0 and r["hnsw_ms"] > 0
    # 20 vectors and ef_search >= 40: HNSW sees them all, so it matches exact search
    assert all(g["overlap@k"] == 1.0 for g in out["summary"])
    assert conn.execute("SHOW enable_seqscan").fetchone()[0] == "on"   # reset afterwards
