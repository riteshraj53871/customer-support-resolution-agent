"""Try policy retrieval from the command line.

Run:  python -m scripts.search_policy "how long do I have to return an item"
      python -m scripts.search_policy "return window" --as-of 2026-03-01
      python -m scripts.search_policy "approval" --doc refund_policy --top-k 2
"""
import argparse
from datetime import date

from app.db.session import SessionLocal
from app.policies.embeddings import Embedder, get_embedder
from app.policies.retrieval import active_versions, search_policy


def main(argv: list[str] | None = None, embedder: Embedder | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--as-of", type=date.fromisoformat, default=None, help="YYYY-MM-DD")
    parser.add_argument("--doc", action="append", dest="docs", help="limit to a doc_key")
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args(argv)

    embedder = embedder or get_embedder()
    with SessionLocal() as session:
        as_of = args.as_of or date.today()
        print(f"Policies in force on {as_of}: {active_versions(session, as_of)}\n")
        hits = search_policy(
            session, args.query, embedder, as_of=as_of, doc_keys=args.docs, top_k=args.top_k
        )
        if not hits:
            print("No applicable policy found. The workflow must escalate.")
            return
        for h in hits:
            print(f"{h.citation}   similarity={h.similarity}")
            print(f"    [{h.section_title}] {h.content[:110]}...")


if __name__ == "__main__":
    main()
