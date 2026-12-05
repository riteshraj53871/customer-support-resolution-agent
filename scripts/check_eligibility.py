from sqlalchemy import select

from app.db.models import Customer, Order
from app.db.session import SessionLocal
from app.services.eligibility import check_refund_eligibility
from app.services.refund_facts import load_refund_facts

with SessionLocal() as s:
    asha = s.scalar(select(Customer).where(Customer.email == "asha@example.com"))
    for o in s.scalars(select(Order).order_by(Order.id)):
        facts = load_refund_facts(s, asha.id, o.id)
        if facts is None:
            print(f"order {o.id:>2}: ACCESS DENIED")
            continue
        r = check_refund_eligibility(facts)
        print(f"order {o.id:>2}: {r.decision.value:<10} {r.reason_code:<22} refundable={r.refundable_amount_minor}")
