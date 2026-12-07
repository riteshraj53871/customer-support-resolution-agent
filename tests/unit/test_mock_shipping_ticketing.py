import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from mock_services.shipping import app as shipping_mod
from mock_services.ticketing import app as ticketing_mod


@pytest.fixture(autouse=True)
def fresh_state():
    shipping_mod.reset_state()
    ticketing_mod.reset_state()
    yield
    shipping_mod.reset_state()
    ticketing_mod.reset_state()


@pytest.fixture
def ship():
    return TestClient(shipping_mod.app)


@pytest.fixture
def tick():
    return TestClient(ticketing_mod.app)


# ---------------- shipping ----------------


def test_default_shipments_match_seed_data(ship):
    assert ship.get("/shipments/1").json()["status"] == "delivered"
    assert ship.get("/shipments/8").json()["status"] == "in_transit"


def test_unknown_shipment_is_404(ship):
    assert ship.get("/shipments/999").status_code == 404


def test_shipping_unavailable_fault_then_recovers(ship):
    ship.post("/admin/faults", json={"mode": "unavailable", "times": 2})
    assert ship.get("/shipments/1").status_code == 503
    assert ship.get("/shipments/1").status_code == 503
    assert ship.get("/shipments/1").status_code == 200


def test_admin_can_change_a_shipment(ship):
    ship.post("/admin/shipments", json={"order_id": 8, "status": "delayed", "last_update": "Weather"})
    assert ship.get("/shipments/8").json()["status"] == "delayed"


# ---------------- ticketing ----------------

UPDATE = {"update_id": "upd-0001-abc", "status": "resolved", "note": "Refund confirmed."}


def test_update_is_applied(tick):
    r = tick.post("/tickets/7/updates", json=UPDATE)
    assert r.status_code == 201
    assert r.json()["replayed"] is False
    assert tick.get("/tickets/7").json()["status"] == "resolved"


def test_same_update_id_is_applied_only_once(tick):
    tick.post("/tickets/7/updates", json=UPDATE)
    again = tick.post("/tickets/7/updates", json=UPDATE)
    assert again.status_code == 200
    assert again.json()["replayed"] is True
    assert tick.get("/tickets/7").json()["update_count"] == 1


def test_unavailable_fault_applies_nothing(tick):
    tick.post("/admin/faults", json={"mode": "unavailable", "times": 1})
    assert tick.post("/tickets/7/updates", json=UPDATE).status_code == 503
    assert tick.get("/tickets/7").status_code == 404
    assert tick.post("/tickets/7/updates", json=UPDATE).status_code == 201


def test_timeout_after_accept_still_applies_the_update(tick):
    tick.post("/admin/faults", json={"mode": "timeout_after_accept", "times": 1, "delay_seconds": 0.5})

    async def scenario():
        transport = httpx.ASGITransport(app=ticketing_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://mock") as ac:
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(ac.post("/tickets/7/updates", json=UPDATE), timeout=0.1)

    asyncio.run(scenario())
    assert tick.get("/tickets/7").json()["update_count"] == 1
    # Retrying the same update does not duplicate it:
    assert tick.post("/tickets/7/updates", json=UPDATE).json()["replayed"] is True
    assert tick.get("/tickets/7").json()["update_count"] == 1


def test_invalid_status_is_rejected(tick):
    bad = {**UPDATE, "status": "banana"}
    assert tick.post("/tickets/7/updates", json=bad).status_code == 422