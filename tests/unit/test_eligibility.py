
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from app.services.eligibility import Decision, RefundFacts, check_refund_eligibility

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)

GOOD = RefundFacts(
    order_status="delivered",
    paid_amount_minor=249900,
    delivered_at=NOW - timedelta(days=10),
    return_status="received",
    inspection_status="passed",
    return_received_at=NOW - timedelta(days=5),
    succeeded_refund_minor=0,
    in_flight_refund_minor=0,
)


def test_happy_path():
    r = check_refund_eligibility(GOOD)
    assert r.decision == Decision.ELIGIBLE
    assert r.refundable_amount_minor == 249900


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"order_status": "shipped"}, "ORDER_NOT_DELIVERED"),
        ({"return_status": None, "inspection_status": None}, "NO_RETURN_FOUND"),
        ({"return_status": "in_transit"}, "RETURN_NOT_RECEIVED"),
        ({"inspection_status": "failed"}, "INSPECTION_FAILED"),
        ({"inspection_status": "not_started"}, "INSPECTION_PENDING"),
        ({"succeeded_refund_minor": 249900}, "ALREADY_REFUNDED"),
        ({"in_flight_refund_minor": 249900}, "ALREADY_PROCESSING"),
    ],
)
def test_ineligible_cases(changes, reason):
    r = check_refund_eligibility(replace(GOOD, **changes))
    assert r.decision == Decision.INELIGIBLE
    assert r.reason_code == reason
    assert r.refundable_amount_minor == 0


def test_outside_window_escalates():
    facts = replace(GOOD, delivered_at=NOW - timedelta(days=90), return_received_at=NOW - timedelta(days=40))
    r = check_refund_eligibility(facts)
    assert r.decision == Decision.ESCALATE
    assert r.refundable_amount_minor == 0


def test_refundable_is_reduced_by_prior_refunds():
    r = check_refund_eligibility(replace(GOOD, succeeded_refund_minor=100000))
    assert r.decision == Decision.ELIGIBLE
    assert r.refundable_amount_minor == 149900


def test_unknown_outcome_blocks_a_second_refund():
    # An in-flight/unknown refund counts as committed money.
    r = check_refund_eligibility(replace(GOOD, in_flight_refund_minor=249900))
    assert r.reason_code == "ALREADY_PROCESSING"


