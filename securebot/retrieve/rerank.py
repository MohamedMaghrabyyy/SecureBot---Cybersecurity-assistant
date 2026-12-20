"""Cross-encoder reranking (design.md §6 step 5).

A cross-encoder reads the question and one chunk together and gives a relevance score, which is
more accurate than comparing two separate vectors but too slow to run on the whole corpus. So it
only reorders the top `rerank.top_n` candidates of the retriever, always with the user's
original question. Candidates beyond `top_n` keep their order after the reranked ones.

The model reads at most its own `max_length` tokens for (question + chunk); longer pairs lose
the end of the chunk. `truncated` counts how often that happens.
"""

from dataclasses import replace
from typing import Any

from securebot.types import Candidate


class Reranker:
    def __init__(self, cfg: dict, model: Any = None):
        """`model` is a sentence-transformers CrossEncoder (a fake in tests); loaded from
        `rerank.model` on first use when not given."""
        self.model_name = cfg["rerank"]["model"]
        self.top_n = cfg["rerank"]["top_n"]
        self._model = model

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model

    def warm_up(self) -> None:
        """Load the model and run it once, so the first question is not charged for loading."""
        self.model.predict([("warm up", "warm up")], show_progress_bar=False)

    def rerank(self, question: str, candidates: list[Candidate]) -> list[Candidate]:
        """The top `top_n` candidates reordered by cross-encoder score (ties keep their
        retriever order), then the rest unchanged. Each reranked candidate gains `rerank` and
        `rerank_rank` scores."""
        head, tail = candidates[:self.top_n], candidates[self.top_n:]
        if not head:
            return list(candidates)
        scores = self.model.predict([(question, c.chunk.text) for c in head],
                                    show_progress_bar=False)
        order = sorted(range(len(head)), key=lambda i: (-float(scores[i]), i))
        ranked = [replace(head[i], scores={**head[i].scores, "rerank": float(scores[i]),
                                           "rerank_rank": rank})
                  for rank, i in enumerate(order, 1)]
        return ranked + list(tail)

    def truncated(self, question: str, texts: list[str]) -> int:
        """How many (question, text) pairs are longer than the model reads."""
        tok = self.model.tokenizer
        limit = self.model.max_length
        lengths = [len(tok(question, t, truncation=False)["input_ids"]) for t in texts]
        return sum(n > limit for n in lengths)
