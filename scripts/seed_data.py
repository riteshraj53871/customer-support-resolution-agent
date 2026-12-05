"""Seed synthetic data. Dev only: wipes the tables first.

Run from the project root:  python -m scripts.seed_data
"""
from datetime import datetime, timedelta, timezone

from sqlalchemy import text

from app.db.models import Customer, Order, OrderItem, ProductReturn, RefundOperation
from app.db.session import SessionLocal

PRICE = 249900  # Rs 2,499.00 in paise


def main() -> None:
    now = datetime.now(timezone.utc)
    rows: list[tuple[int, str, str]] = []

    with SessionLocal() as s:
        s.execute(
            text(
                "TRUNCATE refund_operations, tickets, returns, order_items, orders, customers "
                "RESTART IDENTITY CASCADE"
            )
        )
        asha = Customer(external_auth_subject="auth|asha", name="Asha Verma", email="asha@example.com")
        ravi = Customer(external_auth_subject="auth|ravi", name="Ravi Nair", email="ravi@example.com")
        s.add_all([asha, ravi])
        s.flush()

        def add_order(label, customer, status, delivered_days_ago=None, ret=None, refunds=()):
            delivered_at = (
                now - timedelta(days=delivered_days_ago) if delivered_days_ago is not None else None
            )
            order = Order(
                customer_id=customer.id,
                status=status,
                currency="INR",
                paid_amount_minor=PRICE,
                delivered_at=delivered_at,
            )
            s.add(order)
            s.flush()
            s.add(
                OrderItem(
                    order_id=order.id, product_id="headphones-x1", quantity=1, paid_amount_minor=PRICE
                )
            )
            if ret:
                ret_status, inspection, received_days_ago = ret
                s.add(
                    ProductReturn(
                        order_id=order.id,
                        status=ret_status,
                        inspection_status=inspection,
                        received_at=(
                            now - timedelta(days=received_days_ago)
                            if received_days_ago is not None
                            else None
                        ),
                    )
                )
            for i, st in enumerate(refunds):
                s.add(
                    RefundOperation(
                        order_id=order.id,
                        amount_minor=PRICE,
                        idempotency_key=f"seed-{order.id}-{i}",
                        status=st,
                    )
                )
            rows.append((order.id, label, customer.name))

        add_order("eligible refund", asha, "delivered", 10, ("received", "passed", 5))
        add_order("return still in transit", asha, "delivered", 10, ("in_transit", "not_started", None))
        add_order("inspection failed", asha, "delivered", 12, ("received", "failed", 4))
        add_order("inspection pending", asha, "delivered", 12, ("received", "not_started", 4))
        add_order("already refunded", asha, "delivered", 20, ("received", "passed", 10), ["succeeded"])
        add_order("refund in flight", asha, "delivered", 15, ("received", "passed", 5), ["pending"])
        add_order("outside return window", asha, "delivered", 90, ("received", "passed", 40))
        add_order("order still shipping", asha, "shipped")
        add_order("no return requested", asha, "delivered", 10)
        add_order("someone else's order", ravi, "delivered", 10, ("received", "passed", 5))

        s.commit()

    print("Seeded. Orders:")
    for oid, label, owner in rows:
        print(f"  order {oid:>2}  {label:<26} owner: {owner}")


if __name__ == "__main__":
    main()
