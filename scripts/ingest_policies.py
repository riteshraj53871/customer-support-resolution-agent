"""Load policy files into PostgreSQL (chunks + embeddings). Safe to re-run.

Run:  python -m scripts.ingest_policies [--dir data/policies] [--force]
"""
import argparse
import sys
from pathlib import Path

from app.db.session import SessionLocal
from app.policies.embeddings import Embedder, get_embedder
from app.policies.ingest import PolicyChangedError, ingest_policies
from app.policies.loader import PolicyFormatError, load_policy_directory


def main(argv: list[str] | None = None, embedder: Embedder | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="data/policies")
    parser.add_argument(
        "--force", action="store_true", help="development only: overwrite an edited version"
    )
    args = parser.parse_args(argv)

    try:
        policies = load_policy_directory(Path(args.dir))
    except PolicyFormatError as exc:
        sys.exit(f"Policy files are invalid: {exc}")

    embedder = embedder or get_embedder()
    with SessionLocal() as session:
        try:
            report = ingest_policies(session, policies, embedder, force=args.force)
        except PolicyChangedError as exc:
            session.rollback()
            sys.exit(str(exc))
        session.commit()

    print(f"Embedding model: {embedder.model_name} ({embedder.dim} dims)")
    for title, items in (
        ("added", report.added),
        ("unchanged", report.unchanged),
        ("re-embedded", report.reembedded),
        ("replaced", report.replaced),
    ):
        if items:
            print(f"  {title}: {', '.join(items)}")


if __name__ == "__main__":
    main()
