
import jwt
import pytest
from fastapi.testclient import TestClient

from app.auth.security import create_token, decode_token
from app.config import settings
from app.main import app

SECRET_A = "a" * 40
SECRET_B = "b" * 40


@pytest.fixture(autouse=True)
def secret(monkeypatch):
    monkeypatch.setattr(settings, "jwt_secret", SECRET_A)


def test_round_trip():
    claims = decode_token(create_token("auth|asha"))
    assert claims["sub"] == "auth|asha"
    assert claims["role"] == "customer"


def test_expired_token_rejected():
    with pytest.raises(jwt.ExpiredSignatureError):
        decode_token(create_token("auth|asha", minutes=-1))


def test_token_signed_with_other_secret_rejected(monkeypatch):
    token = create_token("auth|asha")
    monkeypatch.setattr(settings, "jwt_secret", SECRET_B)
    with pytest.raises(jwt.InvalidSignatureError):
        decode_token(token)


def test_ticket_endpoint_requires_token():
    client = TestClient(app)
    body = {"category": "refund_request", "message": "Where is my refund?"}
    assert client.post("/tickets", json=body).status_code == 401


def test_garbage_token_rejected():
    client = TestClient(app)
    r = client.get("/tickets/1", headers={"Authorization": "Bearer not-a-real-token"})
    assert r.status_code == 401


