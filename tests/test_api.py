"""API routes (M6) with a fake backend: no database, no model, no LLM."""

import json

from fastapi.testclient import TestClient

from securebot.api.app import Backend, create_app
from securebot.types import Answer, Candidate, Chunk, Citation, TransformResult

CFG = {"chunking": "overlap", "retriever": "hybrid", "rerank": {"enabled": True, "kind": "llm"},
       "query_transform": "hyde", "context_token_budget": 4000,
       "models": {"generator": "gpt-test"}}
CHUNK = Chunk(chunk_id="overlap-000001", strategy="overlap", sheet_id="PS", section_ids=["PS#a"],
              start_char=0, end_char=10, token_count=3, has_code=False, prefix="",
              text="Use Argon2id.", parent_chunk_id=None)
CIT = Citation(n=1, chunk_id=CHUNK.chunk_id, section_id="PS#a", sheet_title="Password Storage",
               section_heading="Argon2id", url="https://example.test/ps.html#a")


class FakeRetriever:
    parents = {}
    last_transform = TransformResult(["q"], "secret passage")
    last_timings = {"transform": 1, "retrieve": 2, "rerank": 3}

    def __init__(self):
        self.filters = []

    def retrieve(self, question, filters=None):
        self.filters.append(filters)
        return [Candidate(CHUNK, {"rrf": 0.03, "rerank": 1.0})]


class FakeAnswerer:
    def __init__(self):
        self.retriever = FakeRetriever()

    def sources(self, context):
        return [{"n": 1, "chunk_id": CHUNK.chunk_id, "path": "PS › A", "url": CIT.url,
                 "text": CHUNK.text}]

    def stream(self, question, filters=None):
        yield {"type": "sources", "query_strings": ["q"], "sources": self.sources([])}
        yield {"type": "delta", "text": "Use Argon2id [1]."}
        yield {"type": "done", "answer": self.answer(question, filters)}

    def answer(self, question, filters=None):
        self.retriever.retrieve(question, filters)
        return Answer(text="Use Argon2id [1].", refused=False, refusal_gate=None,
                      citations=[CIT], context=[Candidate(CHUNK, {})], query_strings=["q"],
                      timings_ms={"generate": 4}, trace_id=None)


class FakeConn:
    def execute(self, sql, params=None):
        class R:
            def __init__(self, rows): self.rows = rows
            def fetchone(self): return self.rows[0] if self.rows else None
            def fetchall(self): return self.rows
        if "FROM sheets WHERE" in sql:
            return R([("PS", "Password Storage", "https://example.test/ps.html", False, 900)]
                     if params == ("PS",) else [])
        if "FROM sections WHERE" in sql:
            return R([("PS#a", 2, "Argon2id", "Password Storage › Argon2id", "a")])
        return R([(7,)])


def client():
    answerer = FakeAnswerer()
    return TestClient(create_app(Backend(CFG, answerer, FakeConn()))), answerer


def test_ask_returns_the_documented_shape():
    c, _ = client()
    r = c.post("/ask", json={"question": "How to store passwords?"}).json()
    assert set(r) == {"answer", "refused", "refusal_gate", "citations", "sources",
                      "query_strings", "config", "timings_ms", "trace_id"}
    assert r["citations"][0]["url"] == CIT.url
    assert r["config"]["query_transform"] == "hyde"
    assert "secret passage" not in json.dumps(r)   # the HyDE passage never reaches the user


def test_ask_passes_filters_and_rejects_an_empty_question():
    c, a = client()
    c.post("/ask", json={"question": "q", "filters": {"exclude_framework": True}})
    assert a.retriever.filters[-1] == {"exclude_framework": True}
    assert c.post("/ask", json={"question": ""}).status_code == 422


def test_stream_sends_server_sent_events_in_order():
    c, _ = client()
    with c.stream("POST", "/ask/stream", json={"question": "q"}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    assert [e["type"] for e in events] == ["sources", "delta", "done"]
    assert events[-1]["answer"]["citations"][0]["n"] == 1


def test_retrieve_lists_ranked_chunks_with_scores():
    c, _ = client()
    r = c.post("/retrieve", json={"question": "q"}).json()
    assert r["results"][0]["rank"] == 1 and r["results"][0]["scores"]["rerank"] == 1.0
    assert r["query_strings"] == ["q"]


def test_sheets_and_health():
    c, _ = client()
    s = c.get("/sheets/PS").json()
    assert s["sections"][0]["url"] == "https://example.test/ps.html#a"
    assert c.get("/sheets/Nope").status_code == 404
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["counts"] == {"sheets": 7, "sections": 7, "chunks": 7}


def test_page_is_served():
    c, _ = client()
    r = c.get("/")
    assert r.status_code == 200 and "SecureBot" in r.text
