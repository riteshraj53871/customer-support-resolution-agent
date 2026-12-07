import httpx
import pytest

from app.services.payment_client import (
    PaymentClient,
    ProviderRejected,
    ProviderTimeout,
    ProviderUnavailable,
)

OK = {
    "reference": "prov_1",
    "idempotency_key": "refund-key-0001",
    "order_id": 1,
    "amount_minor": 249900,
    "currency": "INR",
    "status": "processing",
}


def make_client(handler) -> PaymentClient:
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://provider")
    return PaymentClient(http=http)


def create(client):
    return client.create_refund(idempotency_key="refund-key-0001", order_id=1, amount_minor=249900)


def test_success_is_parsed():
    c = make_client(lambda req: httpx.Response(201, json=OK))
    assert create(c).reference == "prov_1"


def test_sends_the_idempotency_key_header():
    seen = {}

    def handler(req):
        seen["key"] = req.headers["Idempotency-Key"]
        return httpx.Response(201, json=OK)

    create(make_client(handler))
    assert seen["key"] == "refund-key-0001"


def test_timeout_maps_to_provider_timeout():
    def handler(req):
        raise httpx.ReadTimeout("slow", request=req)

    with pytest.raises(ProviderTimeout):
        create(make_client(handler))


def test_connection_error_maps_to_unavailable():
    def handler(req):
        raise httpx.ConnectError("refused", request=req)

    with pytest.raises(ProviderUnavailable):
        create(make_client(handler))


def test_5xx_maps_to_unavailable():
    c = make_client(lambda req: httpx.Response(503, json={"detail": {}}))
    with pytest.raises(ProviderUnavailable):
        create(c)


def test_4xx_maps_to_rejected_with_code():
    body = {"detail": {"error_code": "IDEMPOTENCY_KEY_REUSED", "message": "no"}}
    c = make_client(lambda req: httpx.Response(409, json=body))
    with pytest.raises(ProviderRejected) as exc:
        create(c)
    assert exc.value.error_code == "IDEMPOTENCY_KEY_REUSED"


def test_find_by_key_returns_none_on_404():
    c = make_client(lambda req: httpx.Response(404, json={"detail": {"error_code": "NOT_FOUND"}}))
    assert c.find_refund_by_key("refund-key-0001") is None