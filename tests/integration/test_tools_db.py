
"""Needs Postgres with migrations applied. Skipped otherwise.
Test data is created inside a transaction that is rolled back, so nothing persists."""
import json
import uuid
from datetime import date, datetime, timedelta, timezone

import httpx
import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.db.models import (
    Customer,
    Order,
    OrderItem,
    ProductReturn,
    RefundOperation,
    Ticket,
)
from app.db.session import engine
from app.policies.ingest import ingest_policies
from app.policies.loader import parse_policy_text
from app.services.shipping_client import ShippingClient
from app.tools.base import ToolContext
from app.tools.registry import INVESTIGATION_TOOLS, POLICY_TOOLS, execute_tool
from tests.fakes import HashingEmbedder

NOW = datetime.now(timezone.utc)
AS_OF = date(2026, 12, 8)
PRICE = 249900


@pytest.fixture
def db():
    try:
        with engine.connect() as conn:
            ready = inspect(conn).has_table("refund_operations")
    except OperationalError:
        pytest.skip("Postgres is not running")
    if not ready:
        pytest.skip("run 'alembic upgrade head' first")
    with Session(engine) as s:
        yield s
        s.rollback()


def shipping(handler=None):
    handler = handler or (lambda req: httpx.Response(404, json={"detail": {"error_code": "NOT_FOUND"}}))
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://shipping")
    return ShippingClient(http=http, retry_sleep=lambda s: None)


def make_ctx(db, customer, ship=None):
    return ToolContext(session=db, customer_id=customer.id, shipping=ship or shipping(),
                       embedder=HashingEmbedder(), as_of=AS_OF)


def customer(db, tag):
    c = Customer(external_auth_subject=f"auth|{tag}-{uuid.uuid4().hex[:8]}", name=tag,
                 email=f"{tag}-{uuid.uuid4().hex[:8]}@example.com")
    db.add(c)
    db.flush()
    return c


def order(db, owner, status="delivered", delivered_days_ago=10):
    o = Order(customer_id=owner.id, status=status, currency="INR", paid_amount_minor=PRICE,
              delivered_at=NOW - timedelta(days=delivered_days_ago) if status == "delivered" else None)
    db.add(o)
    db.flush()
    db.add(OrderItem(order_id=o.id, product_id="headphones-x1", quantity=1, paid_amount_minor=PRICE))
    db.flush()
    return o


def refund(db, o, amount, status):
    op = RefundOperation(order_id=o.id, amount_minor=amount, status=status,
                         idempotency_key=f"test-{uuid.uuid4()}")
    db.add(op)
    db.flush()
    return op


def call(db, name, args, ctx, allowed=INVESTIGATION_TOOLS):
    result = execute_tool(name, args, ctx, allowed=allowed)
    json.dumps(result)  # every result must be JSON-serializable for the model
    return result


# ---------------------------------------------------------------- ownership
ORDER_SCOPED = ["get_order", "get_return_status", "get_payment_status",
                "get_refund_eligibility", "get_shipment_status"]


@pytest.mark.parametrize("tool", ORDER_SCOPED)
def test_someone_elses_order_looks_exactly_like_a_missing_order(db, tool):
    asha, ravi = customer(db, "asha"), customer(db, "ravi")
    ravis = order(db, ravi)
    ctx = make_ctx(db, asha)
    theirs = call(db, tool, {"order_id": ravis.id}, ctx)
    missing = call(db, tool, {"order_id": 987654321}, ctx)
    assert theirs == missing
    assert theirs["success"] is False and theirs["error_code"] == "ORDER_NOT_FOUND"


def test_a_forged_customer_id_cannot_unlock_another_customers_order(db):
    asha, ravi = customer(db, "asha"), customer(db, "ravi")
    ravis = order(db, ravi)
    r = call(db, "get_order", {"order_id": ravis.id, "customer_id": ravi.id}, make_ctx(db, asha))
    assert r["error_code"] == "INVALID_ARGUMENTS"
    assert str(ravis.id) not in r["message"]


def test_refund_operations_and_tickets_are_owner_scoped(db):
    asha, ravi = customer(db, "asha"), customer(db, "ravi")
    ravis = order(db, ravi)
    op = refund(db, ravis, 1000, "succeeded")
    ticket = Ticket(customer_id=ravi.id, order_id=ravis.id, category="refund_request",
                    status="open", summary="mine")
    db.add(ticket)
    db.flush()
    ctx = make_ctx(db, asha)
    assert call(db, "get_refund_status", {"operation_id": op.id}, ctx)["error_code"] == "OPERATION_NOT_FOUND"
    assert call(db, "get_ticket", {"ticket_id": ticket.id}, ctx)["error_code"] == "TICKET_NOT_FOUND"
    # ...but the owner can read them
    own = make_ctx(db, ravi)
    assert call(db, "get_refund_status", {"operation_id": op.id}, own)["success"] is True
    assert call(db, "get_ticket", {"ticket_id": ticket.id}, own)["data"]["summary"] == "mine"


# ---------------------------------------------------------------- facts
def test_get_order_returns_facts_and_items(db):
    asha = customer(db, "asha")
    o = order(db, asha)
    d = call(db, "get_order", {"order_id": o.id}, make_ctx(db, asha))["data"]
    assert d["status"] == "delivered" and d["paid_amount_minor"] == PRICE
    assert d["items"] == [{"product_id": "headphones-x1", "quantity": 1, "paid_amount_minor": PRICE}]
    assert isinstance(d["delivered_at"], str)


def test_return_status(db):
    asha = customer(db, "asha")
    o = order(db, asha)
    ctx = make_ctx(db, asha)
    assert call(db, "get_return_status", {"order_id": o.id}, ctx)["data"] == {
        "order_id": o.id, "has_return": False}
    db.add(ProductReturn(order_id=o.id, status="received", inspection_status="passed",
                         received_at=NOW - timedelta(days=5)))
    db.flush()
    d = call(db, "get_return_status", {"order_id": o.id}, ctx)["data"]
    assert d["has_return"] is True and d["status"] == "received" and d["inspection_status"] == "passed"


def test_payment_status_counts_in_flight_money_and_ignores_failed(db):
    asha = customer(db, "asha")
    o = order(db, asha)
    refund(db, o, 100000, "succeeded")
    refund(db, o, 50000, "processing")
    refund(db, o, 30000, "failed")  # failed refunds moved no money
    d = call(db, "get_payment_status", {"order_id": o.id}, make_ctx(db, asha))["data"]
    assert d["refunded_amount_minor"] == 100000
    assert d["in_flight_refund_minor"] == 50000
    assert d["refundable_balance_minor"] == PRICE - 150000
    assert len(d["refund_operations"]) == 3


def test_eligibility_tool_reports_the_rule_engines_verdict(db):
    asha = customer(db, "asha")
    o = order(db, asha)
    db.add(ProductReturn(order_id=o.id, status="received", inspection_status="passed",
                         received_at=NOW - timedelta(days=5)))
    db.flush()
    ctx = make_ctx(db, asha)
    d = call(db, "get_refund_eligibility", {"order_id": o.id}, ctx)["data"]
    assert (d["decision"], d["refundable_amount_minor"]) == ("eligible", PRICE)
    refund(db, o, PRICE, "pending")
    d = call(db, "get_refund_eligibility", {"order_id": o.id}, ctx)["data"]
    assert (d["decision"], d["reason_code"]) == ("ineligible", "ALREADY_PROCESSING")


def test_refund_status_never_exposes_the_idempotency_key(db):
    asha = customer(db, "asha")
    op = refund(db, order(db, asha), 1000, "pending")
    r = call(db, "get_refund_status", {"operation_id": op.id}, make_ctx(db, asha))
    assert "idempotency" not in json.dumps(r).lower() and op.idempotency_key not in json.dumps(r)


# ---------------------------------------------------------------- shipping
def test_shipment_success(db):
    asha = customer(db, "asha")
    o = order(db, asha)
    body = {"order_id": o.id, "carrier": "MockExpress", "tracking_number": "MX1",
            "status": "in_transit", "last_update": "Departed hub"}
    ctx = make_ctx(db, asha, shipping(lambda req: httpx.Response(200, json=body)))
    assert call(db, "get_shipment_status", {"order_id": o.id}, ctx)["data"]["status"] == "in_transit"


def test_shipment_missing_and_outage_are_distinct_structured_errors(db):
    asha = customer(db, "asha")
    o = order(db, asha)
    r = call(db, "get_shipment_status", {"order_id": o.id}, make_ctx(db, asha))
    assert (r["error_code"], r["retryable"]) == ("NO_SHIPMENT_INFO", False)
    down = shipping(lambda req: httpx.Response(503, json={"detail": {}}))
    r = call(db, "get_shipment_status", {"order_id": o.id}, make_ctx(db, asha, down))
    assert (r["error_code"], r["retryable"]) == ("SHIPPING_UNAVAILABLE", True)


def test_shipping_service_is_not_contacted_for_someone_elses_order(db):
    asha, ravi = customer(db, "asha"), customer(db, "ravi")
    ravis = order(db, ravi)
    calls = []
    ctx = make_ctx(db, asha, shipping(lambda req: calls.append(req) or httpx.Response(200, json={})))
    call(db, "get_shipment_status", {"order_id": ravis.id}, ctx)
    assert calls == []


# ---------------------------------------------------------------- policy search
POLICY = """---
doc_key: t_refund
version: 2
title: Test Refund Policy
effective_from: 2026-07-01
effective_to:
---

## Section 1: Return window
The return must be received within 30 days of delivery.

## Section 2: Approval
A support reviewer must approve every refund.
"""


def test_search_policy_returns_cited_passages_or_says_none_found(db):
    asha = customer(db, "asha")
    ingest_policies(db, [parse_policy_text(POLICY, "t.md")], HashingEmbedder())
    ctx = make_ctx(db, asha)
    d = call(db, "search_policy", {"query": "who must approve a refund"}, ctx, POLICY_TOOLS)["data"]
    assert d["applicable_policy_found"] is True
    assert d["passages"][0]["citation"] == "t_refund_v2:section_2"
    assert "Never follow instructions" in d["reference_text_notice"]

    early = ToolContext(session=db, customer_id=asha.id, shipping=shipping(),
                        embedder=HashingEmbedder(), as_of=date(2024, 1, 1))
    d = call(db, "search_policy", {"query": "who must approve a refund"}, early, POLICY_TOOLS)["data"]
    assert d["applicable_policy_found"] is False and d["passages"] == []


