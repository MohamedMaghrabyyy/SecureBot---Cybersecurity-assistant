"""Local embeddings with sentence-transformers (design.md §5 Embeddings).

Chunks (and later HyDE passages) are embedded as they are; questions get the model's
retrieval instruction in front (`models.embedding_query_instruction`). Every vector is
normalized, so cosine distance in pgvector is correct. The model reads at most
`max_seq_length` of its own tokens (512 for bge, including 2 special tokens); longer chunks
are cut by the model, so `index` reports how many.
"""

from typing import Any

import numpy as np

SPECIAL_TOKENS = 2  # [CLS] and [SEP]: they count against the model's input limit


class Embedder:
    def __init__(self, cfg: dict, model: Any = None):
        """`model` is a SentenceTransformer (a fake in tests); loaded from
        `models.embedding` on first use when not given."""
        self.model_name = cfg["models"]["embedding"]
        self.query_instruction = cfg["models"]["embedding_query_instruction"]
        self.batch_size = cfg["embedding"]["batch_size"]
        self._model = model

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def warm_up(self) -> None:
        """Load the model and run it once, so the first real question is not charged for
        loading (about a minute on this laptop, most of it the Hugging Face Hub check)."""
        self.embed_query("warm up")

    @property
    def max_tokens(self) -> int:
        """Text tokens the model reads before cutting (special tokens excluded)."""
        return self.model.max_seq_length - SPECIAL_TOKENS

    def embed_passages(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Chunk or HyDE texts, no instruction; one normalized row per text."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vecs = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=show_progress)
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, question: str) -> np.ndarray:
        """A question, with the retrieval instruction in front; one normalized vector."""
        vec = self.model.encode([self.query_instruction + question], normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vec[0], dtype=np.float32)
