"""tracing.py: a no-op without LangFuse keys, and the right client calls with them.
Uses a fake client: no network, and the real .env is never read."""

import sys
from contextlib import contextmanager

import pytest

from securebot import tracing


class FakeObservation:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def update(self, **kw):
        self.log.append(("update", self.name, kw))


class FakeClient:
    def __init__(self):
        self.log = []

    @contextmanager
    def start_as_current_observation(self, *, name, metadata=None):
        self.log.append(("start", name, metadata))
        yield FakeObservation(self.log, name)
        self.log.append(("end", name))

    def get_current_trace_id(self):
        return "trace-1"

    def create_score(self, **kw):
        self.log.append(("score", kw))

    def flush(self):
        self.log.append(("flush",))


@pytest.fixture
def no_keys(monkeypatch):
    monkeypatch.setattr(tracing, "load_env", lambda: None)  # keep the real .env out
    for k in tracing.KEY_VARS:
        monkeypatch.delenv(k, raising=False)
    tracing.reset()
    yield
    tracing.reset()


@pytest.fixture
def fake(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(tracing, "_make_client", lambda: client)
    tracing.reset()
    yield client
    tracing.reset()


def test_no_keys_means_no_op(no_keys):
    assert not tracing.enabled()
    with tracing.span("bm25", k=50) as s:
        s.update(output=[1, 2], n_hits=2)
    assert tracing.current_trace_id() is None
    tracing.score("trace-1", "rr", 1.0)  # must not raise
    tracing.flush()


def test_no_keys_does_not_import_langfuse(no_keys, monkeypatch):
    monkeypatch.delitem(sys.modules, "langfuse", raising=False)
    with tracing.span("bm25"):
        pass
    assert "langfuse" not in sys.modules


def test_one_key_missing_is_still_off(no_keys, monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    tracing.reset()
    assert not tracing.enabled()


def test_span_records_attrs_and_update(fake):
    with tracing.span("bm25", strategy="structure", k=50) as s:
        s.update(output=["c1"], n_hits=1)
    assert fake.log == [
        ("start", "bm25", {"strategy": "structure", "k": 50}),
        ("update", "bm25", {"output": ["c1"], "metadata": {"n_hits": 1}}),
        ("end", "bm25"),
    ]


def test_span_without_attrs_sends_no_metadata(fake):
    with tracing.span("fusion"):
        pass
    assert fake.log[0] == ("start", "fusion", None)


def test_nested_spans_open_inside_the_outer_one(fake):
    with tracing.span("question"):
        with tracing.span("bm25"):
            pass
    assert [e[:2] for e in fake.log] == [("start", "question"), ("start", "bm25"),
                                         ("end", "bm25"), ("end", "question")]


def test_error_marks_span_and_reraises(fake):
    with pytest.raises(ValueError, match="boom"):
        with tracing.span("rerank"):
            raise ValueError("boom")
    assert ("update", "rerank", {"level": "ERROR", "status_message": "ValueError: boom"}) in fake.log


def test_score_and_flush(fake):
    with tracing.span("question"):
        tid = tracing.current_trace_id()
    tracing.score(tid, "recall@budget", 0.67)
    tracing.score(None, "rr", 1.0)  # no trace: ignored
    tracing.flush()
    assert fake.log[-2:] == [
        ("score", {"trace_id": "trace-1", "name": "recall@budget", "value": 0.67, "comment": None,
                   "score_id": "trace-1-recall@budget"}),  # same id on a rescore: replaced
        ("flush",),
    ]


def test_client_is_created_once(monkeypatch):
    calls = []
    monkeypatch.setattr(tracing, "_make_client", lambda: calls.append(1) or FakeClient())
    tracing.reset()
    for _ in range(3):
        with tracing.span("bm25"):
            pass
    tracing.reset()
    assert calls == [1]
