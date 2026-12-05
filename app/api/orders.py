
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.auth.deps import get_current_customer
from app.db.models import Customer
from app.db.session import get_session
from app.schemas.tickets import EligibilityOut
from app.services.eligibility import check_refund_eligibility
from app.services.refund_facts import load_refund_facts

router = APIRouter(prefix="/orders", tags=["orders"])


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
