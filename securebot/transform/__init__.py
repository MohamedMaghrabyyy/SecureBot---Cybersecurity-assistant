"""Query transforms (design.md §7): `query_transform: none | rewrite | expand | hyde`.

- rewrite: one LLM-written query in security terms replaces the question (BM25 and dense).
- expand: the question plus 3 LLM-written queries, each searched; all lists fused by RRF.
- hyde: an LLM-written cheat-sheet-style passage; dense embeds it (no instruction prefix),
  BM25 keeps the original question. The passage never reaches the context or the user.

Every reply is cached on disk (`.cache/transform/`), keyed by mode + prompt version + model +
question, so eval reruns are repeatable (gpt-6-luna has no temperature 0) and free. An
unusable reply raises `TransformReplyError` and is not cached.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from securebot import tracing
from securebot.types import TransformResult

PROMPTS_DIR = Path(__file__).parents[2] / "prompts"
CACHE_DIR = Path(__file__).parents[2] / ".cache" / "transform"
MODES = ("none", "rewrite", "expand", "hyde")


class TransformReplyError(ValueError):
    """The LLM reply could not be used (empty, or not a JSON list for expand)."""


def parse_rewrite(reply: str) -> str:
    text = reply.strip().strip('"').strip()
    if not text:
        raise TransformReplyError("empty rewrite")
    return text


def parse_expand(reply: str) -> list[str]:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply.strip())
    try:
        items = json.loads(text)
    except json.JSONDecodeError as e:
        raise TransformReplyError(f"expand reply is not JSON: {reply[:200]!r}") from e
    if not isinstance(items, list):
        raise TransformReplyError(f"expand reply is not a list: {reply[:200]!r}")
    queries = [q.strip() for q in items if isinstance(q, str) and q.strip()]
    if not queries:
        raise TransformReplyError("expand reply holds no queries")
    return queries


def parse_hyde(reply: str) -> str:
    text = reply.strip()
    if not text:
        raise TransformReplyError("empty HyDE passage")
    return text


class Transformer:
    def __init__(self, cfg: dict, client: Any = None, cache_dir: Path = CACHE_DIR):
        self.mode = cfg["query_transform"]
        if self.mode not in MODES:
            raise ValueError(f"unknown query_transform {self.mode!r}")
        active = self.mode != "none"
        self.model_name = cfg["models"]["generator"] if active else None
        self.prompt_version = cfg["prompts"][self.mode] if active else None
        self.template = ((PROMPTS_DIR / f"{self.prompt_version}.txt").read_text(encoding="utf-8")
                         if self.prompt_version else None)
        self.cache_dir = Path(cache_dir)
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI()
        return self._client

    def _reply(self, question: str) -> tuple[str, bool]:
        """The LLM reply and whether it came from the cache."""
        key = hashlib.sha256(json.dumps([self.mode, self.prompt_version, self.model_name,
                                         question]).encode()).hexdigest()
        path = self.cache_dir / f"{key}.txt"
        if path.exists():
            return path.read_text(encoding="utf-8"), True
        # no temperature: gpt-6-luna rejects 0; the cache gives repeatability
        reply = self.client.responses.create(model=self.model_name,
                                             input=self.template.format(question=question)
                                             ).output_text
        return reply, False

    def _store(self, question: str, reply: str) -> None:
        key = hashlib.sha256(json.dumps([self.mode, self.prompt_version, self.model_name,
                                         question]).encode()).hexdigest()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / f"{key}.txt").write_text(reply, encoding="utf-8")

    def transform(self, question: str) -> TransformResult:
        if self.mode == "none":
            return TransformResult(query_strings=[question], hyde_passage=None)
        with tracing.span("transform", mode=self.mode, model=self.model_name,
                          prompt_version=self.prompt_version) as s:
            reply, cached = self._reply(question)
            if self.mode == "rewrite":
                result = TransformResult(query_strings=[parse_rewrite(reply)], hyde_passage=None)
            elif self.mode == "expand":
                result = TransformResult(query_strings=[question] + parse_expand(reply),
                                         hyde_passage=None)
            else:
                result = TransformResult(query_strings=[question], hyde_passage=parse_hyde(reply))
            if not cached:  # only a usable reply is stored
                self._store(question, reply)
            s.update(output={"query_strings": result.query_strings,
                             "hyde_passage": result.hyde_passage, "cached": cached})
        return result
