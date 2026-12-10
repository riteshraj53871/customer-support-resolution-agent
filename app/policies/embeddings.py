from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

from app.config import settings


class Embedder(Protocol):
    model_name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Local Hugging Face model. The first use downloads it; later runs use the cache."""

    def __init__(self, model_name: str | None = None, dim: int | None = None) -> None:
        self.model_name = model_name or settings.embedding_model
        self.dim = dim or settings.embedding_dim
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.model_name)
            # Newer sentence-transformers renamed this method; support both.
            get_dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
            actual = get_dim()
            if actual != self.dim:
                raise ValueError(
                    f"{self.model_name} produces {actual}-dim vectors but EMBEDDING_DIM={self.dim}. "
                    "Fix .env (and the database column if you are really changing models)."
                )
            self._model = model
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        # Normalized vectors make cosine similarity well behaved.
        vectors = self._load().encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False
        )
        return [v.tolist() for v in vectors]


@lru_cache
def get_embedder() -> Embedder:
    return SentenceTransformerEmbedder()
