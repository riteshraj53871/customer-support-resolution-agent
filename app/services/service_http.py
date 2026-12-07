"""Shared HTTP plumbing for the shipping and ticketing clients.

Errors say what is KNOWN:
  ServiceTimeout      -> unknown outcome (the request may have been processed)
  ServiceUnavailable  -> connection failure or 5xx
  ServiceRejected     -> the service said no (4xx); retrying the same request won't help
"""
import time
from collections.abc import Callable
from typing import TypeVar

import httpx

T = TypeVar("T")


class ServiceTimeout(Exception):
    pass


class ServiceUnavailable(Exception):
    pass


class ServiceRejected(Exception):
    def __init__(self, error_code: str, message: str, status_code: int):
        super().__init__(f"{error_code}: {message}")
        self.error_code = error_code
        self.message = message
        self.status_code = status_code


def send(http: httpx.Client, method: str, url: str, **kwargs) -> httpx.Response:
    try:
        return http.request(method, url, **kwargs)
    except httpx.TimeoutException as exc:  # must be caught before TransportError
        raise ServiceTimeout(str(exc)) from exc
    except httpx.TransportError as exc:
        raise ServiceUnavailable(str(exc)) from exc


def raise_for_error(resp: httpx.Response) -> None:
    if resp.status_code >= 500:
        raise ServiceUnavailable(f"service returned {resp.status_code}")
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", {})
        except ValueError:
            detail = {}
        if not isinstance(detail, dict):
            detail = {"error_code": "INVALID_REQUEST", "message": str(detail)}
        raise ServiceRejected(
            detail.get("error_code", "UNKNOWN"), detail.get("message", ""), resp.status_code
        )


def with_retries(
    fn: Callable[[], T],
    *,
    attempts: int = 3,
    base_delay: float = 0.2,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Bounded retry with exponential backoff.

    Only for reads and for writes that are safe to repeat (idempotent).
    Rejections (4xx) are never retried.
    """
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except (ServiceTimeout, ServiceUnavailable) as exc:
            last = exc
            if attempt < attempts - 1:
                sleep(base_delay * (2**attempt))
    assert last is not None
    raise last