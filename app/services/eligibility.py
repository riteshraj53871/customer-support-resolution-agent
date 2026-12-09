from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum

# Synthetic policy value: the return must be received within this many days of delivery.
RETURN_WINDOW_DAYS = 30


class Decision(str, Enum):
    ELIGIBLE = "eligible"
    INELIGIBLE = "ineligible"
    ESCALATE = "escalate"  # a human must decide


@dataclass(frozen=True)
class RefundFacts:
    order_status: str
    paid_amount_minor: int
    delivered_at: datetime | None
    return_status: str | None
    inspection_status: str | None
    return_received_at: datetime | None
    succeeded_refund_minor: int
    in_flight_refund_minor: int  # pending / submitted / processing / unknown


@dataclass(frozen=True)
class EligibilityResult:
    decision: Decision
    reason_code: str
    refundable_amount_minor: int
    message: str


def refundable_balance_minor(f: RefundFacts) -> int:
    """Amount still refundable after succeeded AND in-flight refunds.
    The single place this is computed, so tools and rules can never disagree."""
    return max(0, f.paid_amount_minor - f.succeeded_refund_minor - f.in_flight_refund_minor)


def _no(reason: str, message: str) -> EligibilityResult:
    return EligibilityResult(Decision.INELIGIBLE, reason, 0, message)


def check_refund_eligibility(f: RefundFacts) -> EligibilityResult:
    if f.order_status != "delivered":
        return _no("ORDER_NOT_DELIVERED", "The order has not been delivered.")

    if f.return_status is None:
        return _no("NO_RETURN_FOUND", "No return exists for this order.")

    if f.return_status != "received":
        return _no("RETURN_NOT_RECEIVED", "The return has not been marked as received.")

    if f.inspection_status == "failed":
        return _no("INSPECTION_FAILED", "The returned item did not pass inspection.")

    if f.inspection_status != "passed":
        return _no("INSPECTION_PENDING", "Inspection of the returned item is not complete.")

    refundable = refundable_balance_minor(f)
    if refundable == 0:
        if f.in_flight_refund_minor > 0:
            return _no("ALREADY_PROCESSING", "A refund for this order is already in progress.")
        return _no("ALREADY_REFUNDED", "This order has already been fully refunded.")

    if f.delivered_at and f.return_received_at:
        if f.return_received_at - f.delivered_at > timedelta(days=RETURN_WINDOW_DAYS):
            return EligibilityResult(
                Decision.ESCALATE,
                "OUTSIDE_RETURN_WINDOW",
                0,
                "The return was received outside the standard window; a reviewer must decide.",
            )

    return EligibilityResult(
        Decision.ELIGIBLE,
        "ELIGIBLE",
        refundable,
        "Return received and inspection passed.",
    )