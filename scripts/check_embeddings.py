"""Check that the embedding model loads, has the right size, and ranks sensibly.
The first run downloads the model (about 100-150 MB). Later runs use the cache.

Run:  python -m scripts.check_embeddings
"""
import sys

from app.config import settings
from app.policies.embeddings import get_embedder

QUERY = "How long do I have to send an item back?"
CANDIDATES = [
    "The return must be received within 30 days of the delivery date.",
    "A support reviewer must approve every refund before it is issued.",
    "Bake the bread at 220 degrees for forty minutes.",
]


def main() -> None:
    embedder = get_embedder()
    print(f"Loading {embedder.model_name} ...")
    vectors = embedder.embed([QUERY, *CANDIDATES])
    dim = len(vectors[0])
    print(f"Vector size: {dim} (EMBEDDING_DIM in .env = {settings.embedding_dim})")
    if dim != settings.embedding_dim:
        sys.exit("MISMATCH: fix EMBEDDING_DIM in .env (the database column is fixed at 384).")

    query, *cands = vectors
    scores = [sum(a * b for a, b in zip(query, c)) for c in cands]  # vectors are normalized
    for text, score in zip(CANDIDATES, scores):
        print(f"  {score:+.3f}  {text}")
    best = scores.index(max(scores))
    print("RESULT:", "PASS" if best == 0 else "UNEXPECTED: the return-window sentence should rank first")


if __name__ == "__main__":
    main()
