"""Reranking (design.md §6 step 5): a cross-encoder (`rerank.kind: cross_encoder`) or an LLM
that orders the candidates in one call (`rerank.kind: llm`, added 2026-12-20).

A cross-encoder reads the question and one chunk together and gives a relevance score, which is
more accurate than comparing two separate vectors but too slow to run on the whole corpus. So it
only reorders the top `rerank.top_n` candidates of the retriever, always with the user's
original question. Candidates beyond `top_n` keep their order after the reranked ones.

The model reads at most its own `max_seq_length` tokens for (question + chunk); longer pairs lose
the end of the chunk. `truncated` counts how often that happens.
"""

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from securebot import tracing
from securebot.types import Candidate

PROMPTS_DIR = Path(__file__).parents[2] / "prompts"
CACHE_DIR = Path(__file__).parents[2] / ".cache" / "rerank_llm"


def make_reranker(cfg: dict) -> "Reranker | LLMReranker":
    """The reranker `rerank.kind` names (default: cross_encoder)."""
    kind = cfg["rerank"].get("kind", "cross_encoder")
    if kind == "llm":
        return LLMReranker(cfg)
    if kind == "qwen3":
        return Qwen3Reranker(cfg)
    return Reranker(cfg)


def _with_ranks(head: list[Candidate], order: list[int], scores: list[float]) -> list[Candidate]:
    return [replace(head[i], scores={**head[i].scores, "rerank": scores[i], "rerank_rank": rank})
            for rank, i in enumerate(order, 1)]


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
        return _with_ranks(head, order, [float(x) for x in scores]) + list(tail)

    def truncated(self, question: str, texts: list[str]) -> int:
        """How many (question, text) pairs are longer than the model reads."""
        tok = self.model.tokenizer
        limit = self.model.max_seq_length
        lengths = [len(tok(question, t, truncation=False)["input_ids"]) for t in texts]
        return sum(n > limit for n in lengths)


def parse_order(reply: str, n: int) -> list[int]:
    """Passage numbers (1-based) in the reply -> 0-based order: out-of-range and repeated
    numbers are dropped, and passages the reply left out follow in their original order."""
    seen: dict[int, None] = {}
    for m in re.findall(r"\d+", reply):
        i = int(m) - 1
        if 0 <= i < n:
            seen.setdefault(i, None)
    return list(seen) + [i for i in range(n) if i not in seen]


class LLMReranker:
    """Orders the top `rerank.top_n` candidates with one LLM call (`models.reranker_llm`,
    prompt `prompts.rerank_llm`), always with the original question. Replies are cached on
    disk by prompt version + model + question + candidate texts, so a rerun makes no call."""

    def __init__(self, cfg: dict, client: Any = None, cache_dir: Path = CACHE_DIR):
        self.top_n = cfg["rerank"]["top_n"]
        self.model_name = cfg["models"]["reranker_llm"]
        self.prompt_version = cfg["prompts"]["rerank_llm"]
        self.template = (PROMPTS_DIR / f"{self.prompt_version}.txt").read_text(encoding="utf-8")
        self.cache_dir = Path(cache_dir)
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI()
        return self._client

    def warm_up(self) -> None:
        """Nothing to load."""

    def _reply(self, question: str, texts: list[str]) -> str:
        key = hashlib.sha256(json.dumps([self.prompt_version, self.model_name, question,
                                         [hashlib.sha256(t.encode()).hexdigest() for t in texts]]
                                        ).encode()).hexdigest()
        path = self.cache_dir / f"{key}.txt"
        if path.exists():
            return path.read_text(encoding="utf-8")
        passages = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts, 1))
        prompt = self.template.format(question=question, passages=passages)
        with tracing.span("rerank_llm", kind="llm", model=self.model_name,
                          prompt_version=self.prompt_version) as s:
            # no temperature: gpt-6-luna rejects 0; the cache gives repeatability
            reply = self.client.responses.create(model=self.model_name, input=prompt).output_text
            s.update(output=reply)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(reply, encoding="utf-8")
        return reply

    def rerank(self, question: str, candidates: list[Candidate]) -> list[Candidate]:
        """The top `top_n` in the LLM's order (`rerank` = 1 / its rank), then the rest."""
        head, tail = candidates[:self.top_n], candidates[self.top_n:]
        if not head:
            return list(candidates)
        order = parse_order(self._reply(question, [c.chunk.text for c in head]), len(head))
        scores = [0.0] * len(head)
        for rank, i in enumerate(order, 1):
            scores[i] = 1.0 / rank
        return _with_ranks(head, order, scores) + list(tail)


class Qwen3Reranker:
    """Qwen3-Reranker (`rerank.kind: qwen3`, `rerank.model`): a small causal LM that answers
    "yes" or "no" to "does this document meet the query?"; the score is P(yes) from the
    last-token logits, following the model card's prompt format. Runs on the GPU when torch
    sees one (`rerank.device`: auto | cpu | cuda)."""

    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on "
              "the Query and the Instruct provided. Note that the answer can only be \"yes\" or "
              "\"no\".<|im_end|>\n<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, cfg: dict, model: Any = None, tokenizer: Any = None):
        r = cfg["rerank"]
        self.model_name = r["model"]
        self.top_n = r["top_n"]
        self.instruction = r.get("instruction") or (
            "Given a question about web application security, judge whether this OWASP Cheat "
            "Sheet passage contains information that answers it")
        self.max_length = r.get("max_length", 2048)
        self.batch_size = r.get("batch_size", 4)
        self.device_pref = r.get("device", "auto")
        self._model, self._tok = model, tokenizer

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        device = ("cuda" if torch.cuda.is_available() else "cpu") if self.device_pref == "auto" \
            else self.device_pref
        self._tok = AutoTokenizer.from_pretrained(self.model_name, padding_side="left")
        dtype = torch.float16 if device == "cuda" else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=dtype).to(device).eval()
        self.device = device

    def warm_up(self) -> None:
        self._load()
        self._scores("warm up", ["warm up"])

    def _scores(self, question: str, texts: list[str]) -> list[float]:
        import torch
        tok, model = self._tok, self._model
        yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
        out: list[float] = []
        for i in range(0, len(texts), self.batch_size):
            pairs = [f"<Instruct>: {self.instruction}\n<Query>: {question}\n<Document>: {t}"
                     for t in texts[i:i + self.batch_size]]
            body = tok(pairs, padding=False, truncation="longest_first", return_attention_mask=False,
                       max_length=self.max_length - len(tok.encode(self.PREFIX + self.SUFFIX)))
            pre, suf = tok.encode(self.PREFIX, add_special_tokens=False), tok.encode(self.SUFFIX, add_special_tokens=False)
            ids = [pre + x + suf for x in body["input_ids"]]
            batch = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                # only the last position's logits: the full (batch x length x 151k vocab)
                # tensor is ~1 GB per batch and overflows a 4 GB card into shared memory
                logits = model(**batch, logits_to_keep=1).logits[:, -1, :]
            pair = torch.stack([logits[:, no], logits[:, yes]], dim=1).float()
            out += torch.softmax(pair, dim=1)[:, 1].tolist()
        return out

    def rerank(self, question: str, candidates: list[Candidate]) -> list[Candidate]:
        """The top `top_n` by P(yes) (ties keep retriever order), then the rest unchanged."""
        head, tail = candidates[:self.top_n], candidates[self.top_n:]
        if not head:
            return list(candidates)
        self._load()
        scores = self._scores(question, [c.chunk.text for c in head])
        order = sorted(range(len(head)), key=lambda i: (-scores[i], i))
        return _with_ranks(head, order, scores) + list(tail)
