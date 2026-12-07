from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.deps import get_current_customer
from app.db.models import Customer, Order
from app.db.session import get_session
from app.schemas.shipments import ShipmentOut
from app.schemas.tickets import EligibilityOut
from app.services.eligibility import check_refund_eligibility
from app.services.refund_facts import load_refund_facts
from app.services.service_http import ServiceRejected, ServiceTimeout, ServiceUnavailable
from app.services.shipping_client import ShippingClient

router = APIRouter(prefix="/orders", tags=["orders"])


@lru_cache
def get_shipping_client() -> ShippingClient:
    return ShippingClient()


@router.get("/{order_id}/refund-eligibility", response_model=EligibilityOut)
def refund_eligibility(
    order_id: int,
    customer: Customer = Depends(get_current_customer),
    session: Session = Depends(get_session),
) -> EligibilityOut:
    facts = load_refund_facts(session, customer.id, order_id)
    if facts is None:
        raise HTTPException(404, "Order not found")
    result = check_refund_eligibility(facts)
    return EligibilityOut(
        order_id=order_id,
        decision=result.decision.value,
        reason_code=result.reason_code,
        refundable_amount_minor=result.refundable_amount_minor,
        message=result.message,
    )


@router.get("/{order_id}/shipment", response_model=ShipmentOut)
def order_shipment(
    order_id: int,
    customer: Customer = Depends(get_current_customer),
    session: Session = Depends(get_session),
    shipping: ShippingClient = Depends(get_shipping_client),
) -> ShipmentOut:
    # Ownership first: never ask the shipping service about someone else's order.
    owned = session.scalar(
        select(Order.id).where(Order.id == order_id, Order.customer_id == customer.id)
    )
    if owned is None:
        raise HTTPException(404, "Order not found")

    try:
        shipment = shipping.get_shipment(order_id)
    except (ServiceTimeout, ServiceUnavailable):
        raise HTTPException(503, "Shipping information is temporarily unavailable")
    except ServiceRejected:
        raise HTTPException(502, "Shipping service error")

    if shipment is None:
        raise HTTPException(404, "No shipment information yet")
    return ShipmentOut(**shipment.__dict__)