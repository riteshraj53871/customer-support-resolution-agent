"""Demo C core: the provider accepts a refund but the response is lost.

Needs the mock running:
    uvicorn mock_services.payments.app:app --port 9001
Run:
    python -m scripts.demo_timeout
"""
import uuid

import httpx

from app.services.payment_client import PaymentClient, ProviderTimeout

admin = httpx.Client(base_url="http://localhost:9001")
admin.post("/admin/reset", params={"settle_seconds": 2})
admin.post("/admin/faults", json={"mode": "timeout_after_accept", "times": 1, "delay_seconds": 3})

client = PaymentClient(timeout=1.0)
# In the real flow this key is generated ONCE and stored in refund_operations.
key = f"refund-{uuid.uuid4()}"
args = dict(idempotency_key=key, order_id=1, amount_minor=249900)

print("1) Calling the provider with a 1s timeout...")
try:
    client.create_refund(**args)
except ProviderTimeout:
    print("   TIMEOUT. Outcome unknown, so we do NOT blindly retry.")

print("2) Asking the provider what happened to our key...")
found = client.find_refund_by_key(key)
print("   Provider has it:", found)

print("3) Retrying with the SAME key...")
retry = client.create_refund(**args)
print("   Same refund returned?", retry.reference == found.reference)

count = len(admin.get("/admin/refunds").json())
print(f"4) Refunds the provider holds for this run: {count}  (must be 1)")