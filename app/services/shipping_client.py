"""Client for the shipping provider."""
from collections.abc import Callable
from dataclasses import dataclass
import time

import httpx

from app.config import settings
from app.services.service_http import raise_for_error, send, with_retries


@dataclass(frozen=True)
class Shipment:
    order_id: int
    carrier: str
    tracking_number: str
    status: str
    last_update: str


class ShippingClient:
    """HTTP client for querying shipment status with bounded retries."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float | None = None,
        http: httpx.Client | None = None,
        retry_sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = http or httpx.Client(
            base_url=base_url or settings.shipping_base_url,
            timeout=timeout if timeout is not None else settings.shipping_timeout_seconds,
        )
        self._retry_sleep = retry_sleep

    def get_shipment(self, order_id: int) -> Shipment | None:
        def _call() -> httpx.Response:
            resp = send(self._http, "GET", f"/shipments/{order_id}")
            if resp.status_code == 404:
                return resp
            raise_for_error(resp)
            return resp

        resp = with_retries(_call, sleep=self._retry_sleep)
        if resp.status_code == 404:
            return None
        data = resp.json()
        return Shipment(
            order_id=data["order_id"],
            carrier=data["carrier"],
            tracking_number=data["tracking_number"],
            status=data["status"],
            last_update=data["last_update"],
        )
