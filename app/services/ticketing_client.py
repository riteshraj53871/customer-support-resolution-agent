"""Client for the external ticketing system."""
from collections.abc import Callable
from dataclasses import dataclass
import time

import httpx

from app.config import settings
from app.services.service_http import raise_for_error, send, with_retries


@dataclass(frozen=True)
class TicketUpdateResult:
    ticket_id: int
    status: str
    update_count: int
    replayed: bool


class TicketingClient:
    """HTTP client for idempotent ticket updates with bounded retries."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float | None = None,
        http: httpx.Client | None = None,
        retry_sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = http or httpx.Client(
            base_url=base_url or settings.ticketing_base_url,
            timeout=timeout if timeout is not None else settings.ticketing_timeout_seconds,
        )
        self._retry_sleep = retry_sleep

    def add_update(
        self,
        *,
        ticket_id: int,
        update_id: str,
        status: str,
        note: str,
    ) -> TicketUpdateResult:
        payload = {"update_id": update_id, "status": status, "note": note}

        def _call() -> httpx.Response:
            resp = send(self._http, "POST", f"/tickets/{ticket_id}/updates", json=payload)
            raise_for_error(resp)
            return resp

        resp = with_retries(_call, sleep=self._retry_sleep)
        data = resp.json()
        return TicketUpdateResult(
            ticket_id=data["ticket_id"],
            status=data["status"],
            update_count=data["update_count"],
            replayed=data["replayed"],
        )
