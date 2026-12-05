
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.deps import get_current_customer
from app.db.models import Customer, Order, Ticket
from app.db.session import get_session
from app.schemas.tickets import TicketCreate, TicketOut

router = APIRouter(prefix="/tickets", tags=["tickets"])


@router.post("", response_model=TicketOut, status_code=201)
def create_ticket(
    body: TicketCreate,
    customer: Customer = Depends(get_current_customer),
    session: Session = Depends(get_session),
) -> Ticket:
    if body.order_id is not None:
        owned = session.scalar(
            select(Order.id).where(Order.id == body.order_id, Order.customer_id == customer.id)
        )
        if owned is None:
            # Same response whether the order doesn't exist or belongs to someone else.
            raise HTTPException(404, "Order not found")

    ticket = Ticket(
        customer_id=customer.id,
        order_id=body.order_id,
        category=body.category,
        status="open",
        summary=body.message,
    )
    session.add(ticket)
    session.commit()
    session.refresh(ticket)
    return ticket


@router.get("/{ticket_id}", response_model=TicketOut)
def get_ticket(
    ticket_id: int,
    customer: Customer = Depends(get_current_customer),
    session: Session = Depends(get_session),
) -> Ticket:
    ticket = session.scalar(
        select(Ticket).where(Ticket.id == ticket_id, Ticket.customer_id == customer.id)
    )
    if ticket is None:
        raise HTTPException(404, "Ticket not found")
    return ticket
