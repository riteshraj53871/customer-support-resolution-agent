import httpx
import pytest

from app.services.service_http import (
    ServiceRejected,
    ServiceTimeout,
    ServiceUnavailable,
    with_retries,
)
from app.services.shipping_client import ShippingClient
from app.services.ticketing_client import TicketingClient

SHIPMENT = {
    "order_id": 8,
    "carrier": "MockExpress",
    "tracking_number": "MX0008",
    "status": "in_transit",
    "last_update": "Departed regional hub",
}


def shipping(handler, sleeps=None):
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://shipping")
    rec = sleeps if sleeps is not None else []
    return ShippingClient(http=http, retry_sleep=rec.append), rec


def ticketing(handler, sleeps=None):
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ticketing")
    rec = sleeps if sleeps is not None else []
    return TicketingClient(http=http, retry_sleep=rec.append), rec


# ---------------- retry helper ----------------


def test_with_retries_gives_up_after_the_limit():
    calls = []

    def always_fails():
        calls.append(1)
        raise ServiceUnavailable("down")

    sleeps = []
    with pytest.raises(ServiceUnavailable):
        with_retries(always_fails, attempts=3, base_delay=0.2, sleep=sleeps.append)
    assert len(calls) == 3
    assert sleeps == [0.2, 0.4]  # backoff doubles, and there is no sleep after the last attempt


def test_with_retries_does_not_retry_rejections():
    calls = []

    def rejected():
        calls.append(1)
        raise ServiceRejected("BAD", "no", 400)

    with pytest.raises(ServiceRejected):
        with_retries(rejected, sleep=lambda s: None)
    assert len(calls) == 1


# ---------------- shipping client ----------------


def test_shipment_is_parsed():
    c, _ = shipping(lambda req: httpx.Response(200, json=SHIPMENT))
    assert c.get_shipment(8).status == "in_transit"


def test_missing_shipment_returns_none():
    c, _ = shipping(lambda req: httpx.Response(404, json={"detail": {"error_code": "NOT_FOUND"}}))
    assert c.get_shipment(8) is None


def test_read_recovers_after_temporary_failures():
    attempts = []

    def handler(req):
        attempts.append(1)
        if len(attempts) < 3:
            return httpx.Response(503, json={"detail": {}})
        return httpx.Response(200, json=SHIPMENT)

    c, sleeps = shipping(handler)
    assert c.get_shipment(8).status == "in_transit"
    assert len(attempts) == 3
    assert sleeps == [0.2, 0.4]


def test_read_gives_up_after_bounded_retries():
    attempts = []

    def handler(req):
        attempts.append(1)
        raise httpx.ReadTimeout("slow", request=req)

    c, _ = shipping(handler)
    with pytest.raises(ServiceTimeout):
        c.get_shipment(8)
    assert len(attempts) == 3


# ---------------- ticketing client ----------------


def test_ticket_update_retries_reuse_the_same_update_id():
    seen_ids = []

    def handler(req):
        import json

        seen_ids.append(json.loads(req.content)["update_id"])
        if len(seen_ids) < 2:
            raise httpx.ConnectError("refused", request=req)
        return httpx.Response(
            201, json={"ticket_id": 7, "status": "resolved", "update_count": 1, "replayed": False}
        )

    c, _ = ticketing(handler)
    result = c.add_update(ticket_id=7, update_id="upd-0001-abc", status="resolved", note="done")
    assert result.status == "resolved"
    assert seen_ids == ["upd-0001-abc", "upd-0001-abc"]