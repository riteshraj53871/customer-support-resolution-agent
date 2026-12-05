from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Order, ProductReturn, RefundOperation
from app.services.eligibility import RefundFacts

IN_FLIGHT = ("pending", "submitted", "processing", "unknown")


def load_refund_facts(session: Session, customer_id: int, order_id: int) -> RefundFacts | None:
    """Return facts for an order, or None if it doesn't exist OR isn't this customer's.

    Ownership is enforced in the query itself. The caller can't tell
    "not found" from "not yours", so nothing about other customers leaks.
    """
    order = session.scalar(
        select(Order).where(Order.id == order_id, Order.customer_id == customer_id)
    )
    if order is None:
        return None

    ret = session.scalar(
        select(ProductReturn)
        .where(ProductReturn.order_id == order_id)
        .order_by(ProductReturn.id.desc())
        .limit(1)
    )

    totals = dict(
        session.execute(
            select(RefundOperation.status, func.coalesce(func.sum(RefundOperation.amount_minor), 0))
            .where(RefundOperation.order_id == order_id)
            .group_by(RefundOperation.status)
        ).all()
    )

    return RefundFacts(
        order_status=order.status,
        paid_amount_minor=order.paid_amount_minor,
        delivered_at=order.delivered_at,
        return_status=ret.status if ret else None,
        inspection_status=ret.inspection_status if ret else None,
        return_received_at=ret.received_at if ret else None,
        succeeded_refund_minor=int(totals.get("succeeded", 0)),
        in_flight_refund_minor=sum(int(totals.get(s, 0)) for s in IN_FLIGHT),
    )
