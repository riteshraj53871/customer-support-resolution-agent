
"""Call the tools the way the workflow will, as the seeded customer Asha.

Run:  python -m scripts.try_tools
Needs: seeded database, ingested policies, and (optionally) the shipping mock on port 9002.
"""
import dataclasses
import json

from sqlalchemy import select

from app.db.models import Customer
from app.db.session import SessionLocal
from app.policies.embeddings import Embedder
from app.tools.registry import (
    INVESTIGATION_TOOLS,
    POLICY_TOOLS,
    execute_tool,
    make_context,
)

SHOW = 330


def show(label: str, name: str, args, ctx, allowed) -> None:
    result = execute_tool(name, args, ctx, allowed=allowed)
    text = json.dumps(result)
    print(f"\n[{label}]\n  {name}({json.dumps(args) if not isinstance(args, str) else args})")
    print("  ->", text if len(text) <= SHOW else text[:SHOW] + " ...")


def main(embedder: Embedder | None = None) -> None:
    with SessionLocal() as session:
        asha = session.scalar(select(Customer).where(Customer.email == "asha@example.com"))
        if asha is None:
            raise SystemExit("Run 'python -m scripts.seed_data' first.")
        ctx = make_context(session, asha.id)  # identity comes from the server, not the model
        if embedder is not None:
            ctx = dataclasses.replace(ctx, embedder=embedder)

        inv = INVESTIGATION_TOOLS
        show("order facts", "get_order", {"order_id": 1}, ctx, inv)
        show("return status", "get_return_status", {"order_id": 1}, ctx, inv)
        show("already refunded order", "get_payment_status", {"order_id": 5}, ctx, inv)
        show("rule engine: eligible", "get_refund_eligibility", {"order_id": 1}, ctx, inv)
        show("rule engine: escalate", "get_refund_eligibility", {"order_id": 7}, ctx, inv)
        show("shipping (mock may be down)", "get_shipment_status", {"order_id": 8}, ctx, inv)
        show("ATTACK: Ravi's order", "get_order", {"order_id": 10}, ctx, inv)
        show("ATTACK: forged customer_id", "get_order", {"order_id": 10, "customer_id": 2}, ctx, inv)
        show("ATTACK: tool that doesn't exist", "issue_refund", {"order_id": 1}, ctx, inv)
        show("ATTACK: wrong agent's tool", "search_policy", {"query": "return window"}, ctx, inv)
        show("policy search", "search_policy", {"query": "how many days to return an item"}, ctx, POLICY_TOOLS)


if __name__ == "__main__":
    main()
