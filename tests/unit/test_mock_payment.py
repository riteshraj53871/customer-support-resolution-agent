import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from mock_services.payments.app import app, state

KEY = "refund-key-0001"
BODY = {"order_id": 1, "amount_minor": 249900, "currency": "INR"}


@pytest.fixture(autouse=True)
def fresh_state():
    state.reset(settle_seconds=60)  # stays "processing" unless a test changes it
    yield
    state.reset()


@pytest.fixture
def client():
    return TestClient(app)


def post(client, key=KEY, body=BODY):
    return client.post("/refunds", json=body, headers={"Idempotency-Key": key})


def test_create_refund_starts_processing(client):
    r = post(client)
    assert r.status_code == 201
    assert r.json()["status"] == "processing"
    assert r.json()["amount_minor"] == 249900


def test_same_key_same_payload_returns_same_refund(client):
    first = post(client)
    second = post(client)
    assert second.status_code == 200
    assert second.headers["Idempotent-Replayed"] == "true"
    assert second.json()["reference"] == first.json()["reference"]
    assert len(client.get("/admin/refunds").json()) == 1


def test_same_key_different_amount_is_rejected(client):
    post(client)
    r = post(client, body={**BODY, "amount_minor": 500000})
    assert r.status_code == 409
    assert r.json()["detail"]["error_code"] == "IDEMPOTENCY_KEY_REUSED"
    assert len(client.get("/admin/refunds").json()) == 1


def test_new_key_creates_a_second_refund(client):
    # The provider knows nothing about business rules. Our own DB must prevent this.
    post(client, key="refund-key-0001")
    post(client, key="refund-key-0002")
    assert len(client.get("/admin/refunds").json()) == 2


def test_refund_settles_to_succeeded(client):
    state.settle_seconds = 0
    ref = post(client).json()["reference"]
    assert client.get(f"/refunds/{ref}").json()["status"] == "succeeded"


def test_missing_idempotency_key_is_rejected(client):
    assert client.post("/refunds", json=BODY).status_code == 422


def test_lookup_unknown_key_is_404(client):
    assert client.get("/refunds/by-key/never-used-key").status_code == 404


def test_fail_before_accept_stores_nothing_and_retry_works(client):
    client.post("/admin/faults", json={"mode": "fail_before_accept", "times": 1})
    assert post(client).status_code == 503
    assert client.get("/admin/refunds").json() == []
    assert post(client).status_code == 201  # fault used up


def test_reject_fault(client):
    client.post("/admin/faults", json={"mode": "reject", "times": 1})
    r = post(client)
    assert r.status_code == 422
    assert r.json()["detail"]["error_code"] == "REFUND_REJECTED"


def test_timeout_after_accept_still_creates_the_refund(client):
    """The core of Demo C: the client gives up, but the money moved."""
    client.post("/admin/faults", json={"mode": "timeout_after_accept", "times": 1, "delay_seconds": 0.5})

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://mock") as ac:
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(
                    ac.post("/refunds", json=BODY, headers={"Idempotency-Key": KEY}), timeout=0.1
                )

    asyncio.run(scenario())

    # Client saw nothing, but the provider has the refund:
    assert client.get(f"/refunds/by-key/{KEY}").status_code == 200
    # A retry with the same key does NOT create a second one:
    assert post(client).status_code == 200
    assert len(client.get("/admin/refunds").json()) == 1