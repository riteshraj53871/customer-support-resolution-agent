"""Client for the payment provider.

The three exceptions tell the caller what is KNOWN about the outcome:

  ProviderTimeout      -> UNKNOWN. The refund may or may not exist. Reconcile first.
  ProviderUnavailable  -> Probably not processed (connection failed / 5xx), but still verify.
  ProviderRejected     -> The provider said no (4xx). Do not retry the same request.
"""
from dataclasses import dataclass

import httpx

from app.config import settings


class ProviderTimeout(Exception):
    pass


class ProviderUnavailable(Exception):
    pass


class ProviderRejected(Exception):
    def __init__(self, error_code: str, message: str, status_code: int):
        super().__init__(f"{error_code}: {message}")
        self.error_code = error_code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class ProviderRefund:
    reference: str
    idempotency_key: str
    order_id: int
    amount_minor: int
    currency: str
    status: str  # "processing" | "succeeded"


class PaymentClient:
    def __init__(
        self,
        base_url: str | None = None,
        timeout: float | None = None,
        http: httpx.Client | None = None,
    ) -> None:
        self._http = http or httpx.Client(
            base_url=base_url or settings.payment_base_url,
            timeout=timeout if timeout is not None else settings.payment_timeout_seconds,
        )

    def _send(self, method: str, url: str, **kwargs) -> httpx.Response:
        try:
            return self._http.request(method, url, **kwargs)
        except httpx.TimeoutException as exc:  # must be caught before TransportError
            raise ProviderTimeout(str(exc)) from exc
        except httpx.TransportError as exc:
            raise ProviderUnavailable(str(exc)) from exc

    @staticmethod
    def _parse(resp: httpx.Response) -> ProviderRefund:
        if resp.status_code >= 500:
            raise ProviderUnavailable(f"provider returned {resp.status_code}")
        if resp.status_code >= 400:
            detail = resp.json().get("detail", {})
            if not isinstance(detail, dict):
                detail = {"error_code": "INVALID_REQUEST", "message": str(detail)}
            raise ProviderRejected(
                detail.get("error_code", "UNKNOWN"), detail.get("message", ""), resp.status_code
            )
        data = resp.json()
        return ProviderRefund(
            reference=data["reference"],
            idempotency_key=data["idempotency_key"],
            order_id=data["order_id"],
            amount_minor=data["amount_minor"],
            currency=data["currency"],
            status=data["status"],
        )

    def create_refund(
        self, *, idempotency_key: str, order_id: int, amount_minor: int, currency: str = "INR"
    ) -> ProviderRefund:
        resp = self._send(
            "POST",
            "/refunds",
            json={"order_id": order_id, "amount_minor": amount_minor, "currency": currency},
            headers={"Idempotency-Key": idempotency_key},
        )
        return self._parse(resp)

    def find_refund_by_key(self, idempotency_key: str) -> ProviderRefund | None:
        """Reconciliation lookup: 'what happened to the request with this key?'"""
        resp = self._send("GET", f"/refunds/by-key/{idempotency_key}")
        if resp.status_code == 404:
            return None
        return self._parse(resp)

    def get_refund(self, reference: str) -> ProviderRefund | None:
        resp = self._send("GET", f"/refunds/{reference}")
        if resp.status_code == 404:
            return None
        return self._parse(resp)
