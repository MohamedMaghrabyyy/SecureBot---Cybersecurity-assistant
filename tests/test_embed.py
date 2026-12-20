"""embed.py with a fake model (no download), and the embedding rows in Postgres (skipped
when the database is down; the test rows are rolled back)."""

import numpy as np
import pytest

from securebot.index.embed import Embedder

CFG = {"models": {"embedding": "fake/bge", "embedding_query_instruction": "Represent: "},
       "embedding": {"batch_size": 2}}


class FakeModel:
    """Returns un-normalized vectors unless asked to normalize, and records its inputs."""
    max_seq_length = 512

    def __init__(self):
        self.calls = []

    def encode(self, texts, normalize_embeddings, convert_to_numpy, show_progress_bar,
               batch_size=32):
        self.calls.append({"texts": list(texts), "batch_size": batch_size,
                           "normalize": normalize_embeddings})
        v = np.array([[len(t), 1.0, 2.0] for t in texts], dtype=np.float64)
        return v / np.linalg.norm(v, axis=1, keepdims=True) if normalize_embeddings else v


def test_passages_are_embedded_without_instruction_and_normalized():
    fake = FakeModel()
    vecs = Embedder(CFG, fake).embed_passages(["chunk one", "two"])
    assert fake.calls[0]["texts"] == ["chunk one", "two"]
    assert fake.calls[0]["batch_size"] == 2 and fake.calls[0]["normalize"] is True
    assert vecs.dtype == np.float32 and vecs.shape == (2, 3)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)


def test_query_gets_the_instruction():
    fake = FakeModel()
    vec = Embedder(CFG, fake).embed_query("How do I store passwords?")
    assert fake.calls[0]["texts"] == ["Represent: How do I store passwords?"]
    assert vec.shape == (3,) and np.isclose(np.linalg.norm(vec), 1.0)


def test_max_tokens_leaves_room_for_special_tokens():
    assert Embedder(CFG, FakeModel()).max_tokens == 510


def test_no_texts_no_call():
    fake = FakeModel()
    assert Embedder(CFG, fake).embed_passages([]).shape[0] == 0
    assert fake.calls == []


def test_embeddings_round_trip_and_missing_list():
    import psycopg

    from securebot.index import db
    try:
        conn = db.connect()
    except (psycopg.OperationalError, RuntimeError):
        pytest.skip("Postgres not reachable (docker compose up -d)")
    model = "__test_model__"
    try:
        missing = db.chunks_missing_embeddings(conn, "structure", model)
        assert missing, "no structure chunks: run `securebot index` first"
        first = missing[0]
        vec = np.zeros(768, dtype=np.float32)
        vec[0] = 1.0
        db.upsert_embeddings(conn, [first.chunk_id], [vec], model)
        after = db.chunks_missing_embeddings(conn, "structure", model)
        assert len(after) == len(missing) - 1 and first.chunk_id not in {c.chunk_id for c in after}
        stored = conn.execute("SELECT embedding FROM chunk_embeddings WHERE chunk_id = %s"
                              " AND model = %s", (first.chunk_id, model)).fetchone()[0]
        assert np.allclose(stored.to_numpy(), vec)
        assert db.count_embeddings(conn, model)["structure"][1] == 1
        with pytest.raises(ValueError):
            db.chunks_missing_embeddings(conn, "hier_parent", model)
    finally:
        conn.rollback()  # nothing from this test stays in the database
        conn.close()


def test_warm_up_runs_the_model_once():
    model = FakeModel()
    Embedder(CFG, model).warm_up()
    assert len(model.calls) == 1
