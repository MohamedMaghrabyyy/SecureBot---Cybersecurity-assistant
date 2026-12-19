"""Token rulers. Chunk sizes are measured with the embedding model's own tokenizer, because
its input limit (512 for bge) is what a chunk must fit into."""

from typing import Protocol


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...

    def spans(self, text: str) -> list[tuple[int, int]]:
        """(start_char, end_char) of every token, in order."""
        ...


class HFTokenCounter:
    """Hugging Face tokenizer of a sentence-transformers model, e.g. BAAI/bge-base-en-v1.5."""

    def __init__(self, model_name: str):
        from transformers import AutoTokenizer
        from transformers.utils import logging

        logging.set_verbosity_error()  # silence 'sequence longer than 512': we only count here
        self.tok = AutoTokenizer.from_pretrained(model_name)

    def count(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def spans(self, text: str) -> list[tuple[int, int]]:
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return [tuple(o) for o in enc["offset_mapping"]]
