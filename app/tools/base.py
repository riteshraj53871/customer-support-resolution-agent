
"""Building blocks for LLM-callable tools.

Rules every tool follows:
  * Identity comes from ToolContext, which the SERVER builds from the authenticated
    request. The model can never supply or change it.
  * Arguments are validated against a strict schema (unknown arguments are rejected).
  * The result is always a structured dict. Failures never raise to the model.
"""
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.policies.embeddings import Embedder
from app.services.shipping_client import ShippingClient


@dataclass(frozen=True)
class ToolContext:
    session: Session
    customer_id: int  # from the verified token, never from model output
    shipping: ShippingClient
    embedder: Embedder
    as_of: date  # which policy versions apply; chosen by workflow code, not the model


class ToolError(Exception):
    """Raised inside handlers; the dispatcher turns it into a structured failure."""

    def __init__(self, error_code: str, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.retryable = retryable


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[ToolContext, Any], dict]


def ok(data: dict) -> dict:
    return {"success": True, "data": data}


def fail(error_code: str, message: str, retryable: bool = False) -> dict:
    return {
        "success": False,
        "error_code": error_code,
        "retryable": retryable,
        "message": message,
    }