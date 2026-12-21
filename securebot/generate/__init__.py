"""Answer generation (design.md §8): retrieve, fill the context, ask the model, post-check.

`Answerer.stream()` yields events so a page can show the answer while it is written:
  {"type": "sources", "query_strings": [...], "sources": [...]}   once, before generation
  {"type": "delta", "text": "..."}                                 raw model text, as it comes
  {"type": "done", "answer": Answer}                               the post-checked answer
The final answer replaces the streamed text: citation mapping and the code check need the
whole reply. `Answerer.answer()` runs the same path and returns only the Answer.

Refusal (two gates, decided 2026-12-20): the retrieval gate fires only when no chunk reaches
the context (a filter cut everything), since the LLM reranker's scores are ranks and cannot
be thresholded; otherwise the model gate (the exact refusal string) decides.

Replies are cached on disk (`.cache/answer/`, key = prompt version + model + question +
context chunk texts), so a repeated question is instant and eval reruns are repeatable.
"""

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterator

from securebot import tracing
from securebot.generate.postcheck import (REFUSAL, check_code, is_refusal, map_citations)
from securebot.generate.sections import SectionInfo, main_section
from securebot.retrieve.context import assemble_context
from securebot.types import Answer, Candidate

PROMPTS_DIR = Path(__file__).parents[2] / "prompts"
CACHE_DIR = Path(__file__).parents[2] / ".cache" / "answer"


def format_context(context: list[Candidate], sections: dict[str, SectionInfo]) -> str:
    """'[n] Sheet › Section' then the chunk text, blocks separated by a blank line."""
    return "\n\n".join(f"[{n}] {main_section(c.chunk, sections).path}\n{c.chunk.text}"
                       for n, c in enumerate(context, 1))


class Answerer:
    def __init__(self, cfg: dict, retriever: Any, sections: dict[str, SectionInfo],
                 client: Any = None, cache_dir: Path = CACHE_DIR):
        self.cfg = cfg
        self.retriever = retriever
        self.sections = sections
        self.model_name = cfg["models"]["generator"]
        self.prompt_version = cfg["prompts"]["answer"]
        self.system = (PROMPTS_DIR / f"{self.prompt_version}.txt").read_text(encoding="utf-8")
        self.cache_dir = Path(cache_dir)
        self._client = client
        self.last_candidates: list[Candidate] = []  # the ranked list behind the latest answer

    @property
    def client(self) -> Any:
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI()
        return self._client

    def sources(self, context: list[Candidate]) -> list[dict]:
        out = []
        for n, c in enumerate(context, 1):
            s = main_section(c.chunk, self.sections)
            out.append({"n": n, "chunk_id": c.chunk.chunk_id, "path": s.path, "url": s.url,
                        "text": c.chunk.text})
        return out

    def _cache_path(self, question: str, context: list[Candidate]) -> Path:
        key = hashlib.sha256(json.dumps(
            [self.prompt_version, self.model_name, question,
             [hashlib.sha256(c.chunk.text.encode()).hexdigest() for c in context]]
        ).encode()).hexdigest()
        return self.cache_dir / f"{key}.txt"

    def _generate(self, question: str, context: list[Candidate]) -> Iterator[str]:
        """Model text pieces; from the cache in one piece when the reply is stored."""
        path = self._cache_path(question, context)
        if path.exists():
            yield path.read_text(encoding="utf-8")
            return
        user = f"Sources:\n\n{format_context(context, self.sections)}\n\nQuestion: {question}"
        parts = []
        # no temperature: gpt-6-luna rejects 0; the cache gives repeatability
        stream = self.client.responses.create(model=self.model_name, instructions=self.system,
                                              input=user, stream=True)
        for event in stream:
            if getattr(event, "type", None) == "response.output_text.delta":
                parts.append(event.delta)
                yield event.delta
        reply = "".join(parts)
        if reply.strip():
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(reply, encoding="utf-8")

    def stream(self, question: str, filters: dict | None = None) -> Iterator[dict]:
        t0 = time.perf_counter()
        cands = self.last_candidates = self.retriever.retrieve(question, filters)
        timings = dict(getattr(self.retriever, "last_timings", {}) or {})
        timings.setdefault("retrieve", round((time.perf_counter() - t0) * 1000))
        with tracing.span("context") as s:
            context = assemble_context(cands, self.cfg, self.retriever.parents)
            s.update(output=[c.chunk.chunk_id for c in context])
        tr = getattr(self.retriever, "last_transform", None)
        query_strings = tr.query_strings if tr else [question]
        yield {"type": "sources", "query_strings": query_strings,
               "sources": self.sources(context)}

        if not context:  # retrieval gate: nothing to answer from, no LLM call
            timings["generate"] = 0
            yield {"type": "delta", "text": REFUSAL}
            yield {"type": "done", "answer": Answer(
                text=REFUSAL, refused=True, refusal_gate="retrieval", citations=[],
                context=context, query_strings=query_strings, timings_ms=timings,
                trace_id=tracing.current_trace_id())}
            return

        t1 = time.perf_counter()
        parts = []
        with tracing.span("generate", model=self.model_name,
                          prompt_version=self.prompt_version) as s:
            for piece in self._generate(question, context):
                parts.append(piece)
                yield {"type": "delta", "text": piece}
            raw = "".join(parts)
            s.update(output=raw)
        timings["generate"] = round((time.perf_counter() - t1) * 1000)

        with tracing.span("postcheck") as s:
            if is_refusal(raw):
                answer = Answer(text=REFUSAL, refused=True, refusal_gate="model", citations=[],
                                context=context, query_strings=query_strings,
                                timings_ms=timings, trace_id=tracing.current_trace_id())
                s.update(output={"refused": True})
            else:
                text, citations, bad = map_citations(raw, context, self.sections)
                cited = [context[c.n - 1].chunk.text for c in citations]
                text, violations = check_code(text, cited)
                answer = Answer(text=text.strip(), refused=False, refusal_gate=None,
                                citations=citations, context=context,
                                query_strings=query_strings, timings_ms=timings,
                                trace_id=tracing.current_trace_id())
                s.update(output={"citations": [c.n for c in citations], "refused": False},
                         bad_citation=bad, code_violation=violations)
        yield {"type": "done", "answer": answer}

    def answer(self, question: str, filters: dict | None = None) -> Answer:
        for event in self.stream(question, filters):
            if event["type"] == "done":
                return event["answer"]
        raise RuntimeError("the answer stream ended without a result")
