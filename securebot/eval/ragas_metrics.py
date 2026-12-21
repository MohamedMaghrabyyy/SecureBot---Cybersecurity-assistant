"""The one module that touches Ragas (design.md §9.2; ragas==0.4.4, whose metric classes and
names change between releases).

Four metrics, all judged by `models.judge` (gpt-6-luna; Ragas maps GPT-5+ models to
temperature 1.0, the model's default, and max_completion_tokens):
- faithfulness: share of the answer's statements supported by the context (answered rows);
- answer_relevancy: how well questions generated from the answer match the question
  (answered rows; embeddings are our local bge model, as for retrieval);
- ragas_context_precision / ragas_context_recall: the context against the reference answer
  (answerable rows; reported only, never deciding).
Citation markers are removed from the answer first. Judge replies are cached on disk
(`.cache/ragas/`), so reruns are repeatable and free.
"""

import asyncio
import math
import re
from pathlib import Path
from typing import Any

CACHE_DIR = Path(__file__).parents[2] / ".cache" / "ragas"
MARKERS = re.compile(r"\s*\[\d+\]")


def strip_markers(text: str) -> str:
    return MARKERS.sub("", text)


def _value(result: Any) -> float | None:
    v = getattr(result, "value", result)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


class BgeEmbeddings:
    """Ragas embedding interface over our bge Embedder (questions get bge's instruction)."""

    def __init__(self, embedder: Any):
        self.embedder = embedder

    def embed_text(self, text: str, **kwargs) -> list[float]:
        return self.embedder.embed_query(text).tolist()

    async def aembed_text(self, text: str, **kwargs) -> list[float]:
        return self.embed_text(text)

    def embed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
        return [self.embed_text(t) for t in texts]

    async def aembed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
        return self.embed_texts(texts)


def make_metrics(cfg: dict, embedder: Any, cache_dir: Path = CACHE_DIR) -> dict:
    """The four Ragas metric objects, wired to the judge model, the cache and bge."""
    from openai import AsyncOpenAI
    from ragas.cache import DiskCacheBackend
    from ragas.embeddings import BaseRagasEmbedding
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (AnswerRelevancy, ContextPrecision, ContextRecall,
                                           Faithfulness)

    class _Emb(BgeEmbeddings, BaseRagasEmbedding):
        pass

    llm = llm_factory(cfg["models"]["judge"], client=AsyncOpenAI(),
                      cache=DiskCacheBackend(str(cache_dir)),
                      max_tokens=cfg["eval"]["ragas_max_tokens"])
    return {"faithfulness": Faithfulness(llm=llm),
            "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=_Emb(embedder)),
            "ragas_context_precision": ContextPrecision(llm=llm),
            "ragas_context_recall": ContextRecall(llm=llm)}


class RagasScorer:
    def __init__(self, metrics: dict, workers: int = 4):
        """`metrics`: name -> object with `async ascore(**kwargs)` (make_metrics; fakes in tests)."""
        self.metrics = metrics
        self.workers = workers

    async def _one(self, row: dict, sem: asyncio.Semaphore) -> dict:
        """row: question, answer (None when refused), contexts, reference (None when unanswerable)."""
        q, ctx = row["question"], row["contexts"]
        jobs = {}
        if row.get("answer") and ctx:
            ans = strip_markers(row["answer"])
            jobs["faithfulness"] = dict(user_input=q, response=ans, retrieved_contexts=ctx)
            jobs["answer_relevancy"] = dict(user_input=q, response=ans)
        if row.get("reference") and ctx:
            jobs["ragas_context_precision"] = dict(user_input=q, reference=row["reference"],
                                                   retrieved_contexts=ctx)
            jobs["ragas_context_recall"] = dict(user_input=q, retrieved_contexts=ctx,
                                                reference=row["reference"])

        async def run(name, kwargs):
            async with sem:
                return name, _value(await self.metrics[name].ascore(**kwargs))
        return dict(await asyncio.gather(*(run(n, k) for n, k in jobs.items())))

    def score(self, rows: list[dict]) -> list[dict]:
        async def go():
            sem = asyncio.Semaphore(self.workers)
            return await asyncio.gather(*(self._one(r, sem) for r in rows))
        return asyncio.run(go())
