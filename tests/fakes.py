"""Test doubles. HashingEmbedder is NOT semantic: it only matches shared words.
It lets us test ingestion, filtering and ranking plumbing without downloading a model."""
import hashlib
import math
import re
from collections.abc import Sequence


class HashingEmbedder:
    def __init__(self, dim: int = 384, model_name: str = "hashing-test-embedder") -> None:
        self.dim = dim
        self.model_name = model_name

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            out.append([x / norm for x in vec])
        return out
