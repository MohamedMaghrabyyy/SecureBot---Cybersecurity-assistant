"""The API and the HTML page (design.md §10): one FastAPI process.

    uvicorn securebot.api.app:app        # loads the models and the index once at startup

POST /ask          question (+ optional filters) -> answer, citations, sources, timings
POST /ask/stream   the same, as server-sent events: sources, delta (raw text), done (checked answer)
POST /retrieve     question -> ranked chunks with every stage's score, no generation
GET  /sheets/{id}  sheet metadata and its sections
GET  /health       index counts and the active config
GET  /             the page

One request runs at a time (a lock): the pipeline shares one database connection, and this
is a single-user demo. Each request is one LangFuse trace (tag `api`).
"""

import json
import queue
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from securebot import tracing

STATIC = Path(__file__).parent / "static"


class Filters(BaseModel):
    sheet_ids: list[str] | None = None
    exclude_framework: bool | None = None
    has_code: bool | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    filters: Filters | None = None


def _filters(req: AskRequest) -> dict | None:
    if req.filters is None:
        return None
    f = {k: v for k, v in req.filters.model_dump().items() if v}
    return f or None


def config_summary(cfg: dict) -> dict:
    return {"chunking": cfg["chunking"], "retriever": cfg["retriever"],
            "rerank": cfg["rerank"]["kind"] if cfg["rerank"]["enabled"] else None,
            "query_transform": cfg["query_transform"],
            "context_token_budget": cfg["context_token_budget"],
            "generator": cfg["models"]["generator"]}


def answer_json(ans, answerer, cfg: dict) -> dict:
    return {"answer": ans.text, "refused": ans.refused, "refusal_gate": ans.refusal_gate,
            "citations": [asdict(c) for c in ans.citations],
            "sources": answerer.sources(ans.context), "query_strings": ans.query_strings,
            "config": config_summary(cfg), "timings_ms": ans.timings_ms,
            "trace_id": ans.trace_id}


class Backend:
    """What the routes need; built from the database at startup, or given by tests."""

    def __init__(self, cfg: dict, answerer: Any, conn: Any):
        self.cfg, self.answerer, self.conn = cfg, answerer, conn
        self.lock = threading.Lock()

    @classmethod
    def from_db(cls) -> "Backend":
        from securebot.config import load_config
        from securebot.generate import Answerer
        from securebot.generate.sections import load_section_info
        from securebot.index import db
        from securebot.retrieve.pipeline import Retriever
        cfg = load_config(Path("config.yaml"))
        conn = db.connect(autocommit=True)
        return cls(cfg, Answerer(cfg, Retriever.from_db(cfg, conn), load_section_info(conn)),
                   conn)


def create_app(backend: Backend | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "backend", None) is None:
            app.state.backend = Backend.from_db()
        yield
        tracing.flush()

    app = FastAPI(title="SecureBot", lifespan=lifespan)
    app.state.backend = backend

    def be() -> Backend:
        return app.state.backend

    @app.get("/")
    def page():
        return FileResponse(STATIC / "index.html")

    @app.post("/ask")
    def ask(req: AskRequest):
        b = be()
        with b.lock, tracing.span("ask", question=req.question, tags=["api"]) as s:
            ans = b.answerer.answer(req.question, _filters(req))
            s.update(output=ans.text, refused=ans.refused)
        return answer_json(ans, b.answerer, b.cfg)

    @app.post("/ask/stream")
    def ask_stream(req: AskRequest):
        b = be()
        events: queue.Queue = queue.Queue()

        def work():  # the whole pipeline in one thread, so its trace spans stay together
            try:
                with b.lock, tracing.span("ask", question=req.question, tags=["api"]) as s:
                    for e in b.answerer.stream(req.question, _filters(req)):
                        if e["type"] == "done":
                            s.update(output=e["answer"].text, refused=e["answer"].refused)
                            e = {"type": "done", "answer": answer_json(e["answer"], b.answerer, b.cfg)}
                        events.put(e)
            except Exception as exc:  # report it to the page instead of hanging the stream
                events.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            events.put(None)

        threading.Thread(target=work, daemon=True).start()

        def sse():
            while (e := events.get()) is not None:
                yield f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    @app.post("/retrieve")
    def retrieve(req: AskRequest):
        b = be()
        r = b.answerer.retriever
        with b.lock, tracing.span("retrieve", question=req.question, tags=["api"]):
            cands = r.retrieve(req.question, _filters(req))
        tr = getattr(r, "last_transform", None)
        return {"query_strings": tr.query_strings if tr else [req.question],
                "config": config_summary(b.cfg),
                "timings_ms": getattr(r, "last_timings", {}),
                "results": [{"rank": i, "chunk_id": c.chunk.chunk_id, "sheet_id": c.chunk.sheet_id,
                             "section_ids": c.chunk.section_ids, "scores": c.scores,
                             "text": c.chunk.text} for i, c in enumerate(cands, 1)]}

    @app.get("/sheets/{sheet_id}")
    def sheet(sheet_id: str):
        b = be()
        with b.lock:
            row = b.conn.execute("SELECT sheet_id, title, url, is_framework, word_count"
                                 " FROM sheets WHERE sheet_id = %s", (sheet_id,)).fetchone()
            if row is None:
                raise HTTPException(404, f"no sheet {sheet_id!r}")
            secs = b.conn.execute("SELECT section_id, level, heading, path, anchor FROM sections"
                                  " WHERE sheet_id = %s ORDER BY start_char", (sheet_id,)).fetchall()
        sid, title, url, fw, words = row
        return {"sheet_id": sid, "title": title, "url": url, "is_framework": fw,
                "word_count": words,
                "sections": [{"section_id": s, "level": lv, "heading": h, "path": p,
                              "url": f"{url}#{a}"} for s, lv, h, p, a in secs]}

    @app.get("/health")
    def health():
        b = be()
        with b.lock:
            counts = {name: b.conn.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
                      for name in ("sheets", "sections")}
            counts["chunks"] = b.conn.execute(
                "SELECT count(*) FROM chunks WHERE strategy = %s",
                (b.cfg["chunking"] if b.cfg["chunking"] != "hierarchical" else "hier_child",)
            ).fetchone()[0]
        return {"status": "ok", "counts": counts, "config": config_summary(b.cfg)}

    return app


app = create_app()
