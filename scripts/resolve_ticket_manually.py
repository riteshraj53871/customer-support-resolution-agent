
"""Week 1 milestone: resolve a refund ticket by hand through the APIs. No LLM.

Needs running: Postgres (seeded), the main API (8000), and the mock payment (9001),
shipping (9002) and ticketing (9003) services.

Usage:  python -m scripts.resolve_ticket_manually [--order 1] [--yes]

You play three roles: the customer, the human reviewer, and the executor.
This is NOT the final executor. Approvals are not stored yet (that is Week 3).
It does follow the safe order of operations: revalidate under a row lock,
reserve the amount, commit, THEN call the provider with a stable idempotency key.
"""
import argparse
import time

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.security import create_token
from app.db.models import Customer, Order, RefundOperation, Ticket
from app.db.session import SessionLocal
from app.services.eligibility import Decision, check_refund_eligibility
from app.services.payment_client import (
    PaymentClient,
    ProviderRejected,
    ProviderTimeout,
    ProviderUnavailable,
)
from app.services.refund_facts import load_refund_facts
from app.services.service_http import ServiceRejected, ServiceTimeout, ServiceUnavailable
from app.services.ticketing_client import TicketingClient

API = "http://localhost:8000"
CUSTOMER_SUBJECT = "auth|asha"


def money(minor: int) -> str:  # display only; all calculations stay in integer minor units
    return f"Rs {minor // 100:,}.{minor % 100:02d}"


def step(n: int, title: str) -> None:
    print(f"\n[{n}] {title}")


def update_ticket(session: Session, ticket_id: int, update_id: str, status: str, note: str) -> None:
    """Our DB first, then the external ticketing system. A failure in the second
    never touches the refund. Only this update is retried (it is idempotent)."""
    ticket = session.get(Ticket, ticket_id)
    ticket.status = status
    session.commit()
    try:
        TicketingClient().add_update(
            ticket_id=ticket_id, update_id=update_id, status=status, note=note
        )
        print(f"    ticket #{ticket_id} -> {status}: {note}")
    except (ServiceTimeout, ServiceUnavailable, ServiceRejected) as exc:
        print(f"    WARNING: external ticket update failed ({exc}).")
        print("    The refund is unaffected. Retry ONLY the ticket update.")


def submit_refund(session: Session, op: RefundOperation, payments: PaymentClient):
    """Call the provider. On any uncertainty, reconcile by key before doing anything else."""
    args = dict(
        idempotency_key=op.idempotency_key, order_id=op.order_id, amount_minor=op.amount_minor
    )
    op.status = "submitted"
    session.commit()
    try:
        return payments.create_refund(**args)
    except (ProviderTimeout, ProviderUnavailable) as exc:
        print(f"    No clear answer from the provider ({type(exc).__name__}).")
        op.status = "unknown"
        session.commit()
        print("    Asking the provider what happened to our key...")
        found = payments.find_refund_by_key(op.idempotency_key)
        if found is not None:
            print(f"    Provider HAS it ({found.reference}). Not retrying.")
            return found
        print("    Provider has no record. Safe to retry with the SAME key.")
        return payments.create_refund(**args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--order", type=int, default=1)
    parser.add_argument("--yes", action="store_true", help="auto-approve (skips the prompt)")
    args = parser.parse_args()
    order_id = args.order

    # ------------------------------------------------------------------ customer
    step(1, "Customer files a ticket (identity comes from the token)")
    api = httpx.Client(
        base_url=API,
        timeout=10,
        headers={"Authorization": f"Bearer {create_token(CUSTOMER_SUBJECT)}"},
    )
    r = api.post(
        "/tickets",
        json={
            "order_id": order_id,
            "category": "refund_request",
            "message": "I returned my headphones but have not received my refund.",
        },
    )
    r.raise_for_status()
    ticket_id = r.json()["id"]
    print(f"    ticket #{ticket_id} created for order {order_id}")

    step(2, "Look up shipment status")
    r = api.get(f"/orders/{order_id}/shipment")
    if r.status_code == 200:
        s = r.json()
        print(f"    {s['carrier']} {s['tracking_number']}: {s['status']} ({s['last_update']})")
    else:
        print(f"    shipment unavailable (HTTP {r.status_code}); continuing")

    step(3, "Check refund eligibility (plain code, no LLM)")
    r = api.get(f"/orders/{order_id}/refund-eligibility")
    r.raise_for_status()
    elig = r.json()
    print(f"    {elig['decision']} / {elig['reason_code']}: {elig['message']}")

    with SessionLocal() as session:
        if elig["decision"] != "eligible":
            final = "escalated" if elig["decision"] == "escalate" else "resolved"
            update_ticket(
                session, ticket_id, f"ticket-{ticket_id}-no-refund", final,
                f"No refund issued. {elig['message']}",
            )
            print("\nNo money moved.")
            return

        # ------------------------------------------------------------ reviewer
        step(4, "Human reviewer decision")
        amount = elig["refundable_amount_minor"]
        print(f"    Proposal: refund {money(amount)} on order {order_id}. Reason: {elig['message']}")
        approved = args.yes or input("    Approve? [y/N] ").strip().lower() == "y"
        if not approved:
            update_ticket(
                session, ticket_id, f"ticket-{ticket_id}-rejected", "resolved",
                "The refund request was reviewed and not approved.",
            )
            print("\nNo money moved.")
            return
        print("    Approved.")

        # ------------------------------------------------------------ executor
        step(5, "Revalidate, reserve, then call the provider")
        customer = session.scalar(
            select(Customer).where(Customer.external_auth_subject == CUSTOMER_SUBJECT)
        )
        # Lock the order row so two simultaneous runs cannot both reserve the same balance.
        session.scalar(
            select(Order)
            .where(Order.id == order_id, Order.customer_id == customer.id)
            .with_for_update()
        )
        facts = load_refund_facts(session, customer.id, order_id)
        result = check_refund_eligibility(facts) if facts else None
        if result is None or result.decision != Decision.ELIGIBLE:
            session.rollback()
            reason = result.reason_code if result else "ORDER_NOT_FOUND"
            print(f"    Revalidation FAILED ({reason}). Nothing reserved, nothing sent.")
            update_ticket(
                session, ticket_id, f"ticket-{ticket_id}-revalidation-failed", "escalated",
                f"Refund was approved but could not be executed ({reason}). Needs review.",
            )
            return

        op = RefundOperation(
            order_id=order_id,
            amount_minor=result.refundable_amount_minor,  # recalculated by code, not taken from the request
            idempotency_key=f"refund-ticket-{ticket_id}-order-{order_id}",
            status="pending",
        )
        session.add(op)
        session.commit()  # reservation is durable BEFORE any network call
        print(f"    reserved {money(op.amount_minor)} as operation #{op.id} (key {op.idempotency_key})")

        payments = PaymentClient()
        try:
            provider = submit_refund(session, op, payments)
        except ProviderRejected as exc:
            op.status = "failed"
            session.commit()
            print(f"    Provider rejected the refund: {exc.error_code}")
            update_ticket(
                session, ticket_id, f"ticket-{ticket_id}-op-{op.id}-failed", "escalated",
                "The payment service rejected the refund. A reviewer will follow up.",
            )
            return
        except (ProviderTimeout, ProviderUnavailable):
            print("    Could not confirm the outcome. Leaving the operation as 'unknown'.")
            update_ticket(
                session, ticket_id, f"ticket-{ticket_id}-op-{op.id}-unknown", "escalated",
                "I couldn't confirm the refund outcome yet. The case is being checked.",
            )
            return

        op.provider_reference = provider.reference
        op.status = provider.status
        session.commit()
        print(f"    provider {provider.reference}: {provider.status}")

        # ------------------------------------------------------------ verify
        step(6, "Verify the external result")
        for _ in range(10):
            if op.status == "succeeded":
                break
            time.sleep(1)
            latest = payments.get_refund(provider.reference)
            if latest is not None and latest.status != op.status:
                op.status = latest.status
                session.commit()
                print(f"    provider now says: {latest.status}")

        step(7, "Update ticket and tell the customer")
        update_id = f"ticket-{ticket_id}-op-{op.id}-{op.status}"
        if op.status == "succeeded":
            update_ticket(
                session, ticket_id, update_id, "resolved",
                f"Your refund of {money(op.amount_minor)} was confirmed by the payment service "
                f"(reference {op.provider_reference}).",
            )
        else:
            update_ticket(
                session, ticket_id, update_id, "open",
                "The payment service accepted your refund request. Processing is still pending.",
            )


if __name__ == "__main__":
    main()
