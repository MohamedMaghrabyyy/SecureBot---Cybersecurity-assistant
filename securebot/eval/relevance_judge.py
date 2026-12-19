"""Relevance judge: one LLM verdict per (question, chunk or section slice), cached forever
(design.md §9.2).

The judge sees the question, the reference answer (a hint, not a template) and one chunk,
and replies RELEVANT or NOT_RELEVANT. Labels are stored in `relevance_labels`, keyed by
question ID + chunk text hash + prompt version + model, so a chunk is judged once however
many runs retrieve it, and a new prompt or model starts a fresh cache.
"""

import hashlib
import re
from pathlib import Path
from typing import Any, Protocol

from securebot import tracing

PROMPTS_DIR = Path(__file__).parents[2] / "prompts"
_VERDICT = re.compile(r"^\W*(NOT_RELEVANT|RELEVANT)\W*$")


class JudgeReplyError(ValueError):
    """The model replied something other than RELEVANT / NOT_RELEVANT; nothing is cached."""


def load_prompt(version: str) -> str:
    return (PROMPTS_DIR / f"{version}.txt").read_text(encoding="utf-8")


def chunk_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_verdict(reply: str) -> bool:
    """'RELEVANT' -> True, 'NOT_RELEVANT' -> False; case and stray punctuation are ignored."""
    m = _VERDICT.match(reply.strip().upper())
    if not m:
        raise JudgeReplyError(f"unexpected judge reply: {reply[:200]!r}")
    return m.group(1) == "RELEVANT"


class LabelStore(Protocol):
    def get(self, question_id: str, chunk_hash: str, prompt_version: str,
            model: str) -> bool | None: ...

    def put(self, question_id: str, chunk_hash: str, prompt_version: str, model: str,
            relevant: bool) -> None: ...

    def relevant_hashes(self, question_id: str, prompt_version: str, model: str) -> set[str]: ...

    def labels(self, question_id: str, prompt_version: str, model: str) -> dict[str, bool]: ...


class PgLabelStore:
    """`relevance_labels` in Postgres. Each new label is committed at once: it cost an API
    call, so a crash later in the run must not lose it (unlike db.py, where the caller owns
    the transaction). Give it its own connection."""

    def __init__(self, conn: Any):
        self.conn = conn

    def get(self, question_id, chunk_hash, prompt_version, model):
        row = self.conn.execute(
            "SELECT relevant FROM relevance_labels WHERE question_id = %s AND chunk_hash = %s"
            " AND prompt_version = %s AND model = %s",
            (question_id, chunk_hash, prompt_version, model),
        ).fetchone()
        return None if row is None else row[0]

    def put(self, question_id, chunk_hash, prompt_version, model, relevant):
        # DO NOTHING: the first label is final, so every run sees the same verdict
        self.conn.execute(
            "INSERT INTO relevance_labels (question_id, chunk_hash, prompt_version, model, relevant)"
            " VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            (question_id, chunk_hash, prompt_version, model, relevant),
        )
        self.conn.commit()

    def relevant_hashes(self, question_id, prompt_version, model):
        """Every chunk text judged relevant for this question, by any run: the pool."""
        rows = self.conn.execute(
            "SELECT chunk_hash FROM relevance_labels WHERE question_id = %s AND prompt_version = %s"
            " AND model = %s AND relevant",
            (question_id, prompt_version, model),
        ).fetchall()
        return {r[0] for r in rows}

    def labels(self, question_id, prompt_version, model):
        """Every label for this question (chunks and section slices): text hash -> relevant."""
        rows = self.conn.execute(
            "SELECT chunk_hash, relevant FROM relevance_labels WHERE question_id = %s"
            " AND prompt_version = %s AND model = %s",
            (question_id, prompt_version, model),
        ).fetchall()
        return dict(rows)


class RelevanceJudge:
    """`judge(...)` returns the cached label, or asks the model once and stores the answer."""

    def __init__(self, client: Any, store: LabelStore, cfg: dict):
        self.client = client  # an openai.OpenAI(); a fake in tests
        self.store = store
        self.model = cfg["models"]["judge"]
        self.prompt_version = cfg["prompts"]["relevance_judge"]
        self.template = load_prompt(self.prompt_version)

    def judge(self, question_id: str, question: str, reference: str | None,
              chunk_text: str) -> bool:
        if reference is None:
            raise ValueError(f"{question_id} has no reference answer (unanswerable rows are not judged)")
        h = chunk_hash(chunk_text)
        with tracing.span("judge", kind="judge", question_id=question_id, chunk_hash=h,
                          prompt_version=self.prompt_version, model=self.model) as s:
            cached = self.store.get(question_id, h, self.prompt_version, self.model)
            if cached is not None:
                s.update(output=cached, cache_hit=True)
                return cached
            prompt = self.template.format(question=question, reference_answer=reference,
                                          chunk_text=chunk_text)
            # no temperature: gpt-6-luna rejects 0, and the cache gives repeatability
            reply = self.client.responses.create(model=self.model, input=prompt).output_text
            relevant = parse_verdict(reply)
            self.store.put(question_id, h, self.prompt_version, self.model, relevant)
            s.update(output=relevant, cache_hit=False)
            return relevant
