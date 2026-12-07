
"""Mock payment provider.

Run:  uvicorn mock_services.payments.app:app --port 9001

Contract (mirrors real providers):
  * POST /refunds needs an Idempotency-Key header.
  * Same key + same payload  -> the SAME refund is returned (nothing new is created).
  * Same key + other payload -> 409 IDEMPOTENCY_KEY_REUSED.
  * A refund is "processing" first and becomes "succeeded" after a settle delay.

State is in memory: restarting this service wipes it (the main app's DB is unaffected).
"""
import asyncio
import time
import uuid
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field

app = FastAPI(title="Mock Payment Provider")


class RefundRequest(BaseModel):
    order_id: int
    amount_minor: int = Field(gt=0)
    currency: str = "INR"


class FaultConfig(BaseModel):
    mode: Literal["none", "fail_before_accept", "timeout_after_accept", "reject"] = "none"
    times: int = Field(default=1, ge=0)  # how many upcoming POSTs are affected
    delay_seconds: float = 3.0  # used by timeout_after_accept


class State:
    def __init__(self) -> None:
        self.reset()

    def reset(self, settle_seconds: float = 2.0) -> None:
        self.refunds: dict[str, dict] = {}  # reference -> record
        self.by_key: dict[str, str] = {}  # idempotency key -> reference
        self.fault_mode = "none"
        self.fault_times = 0
        self.fault_delay = 3.0
        self.settle_seconds = settle_seconds

    def take_fault(self) -> str | None:
        if self.fault_mode != "none" and self.fault_times > 0:
            self.fault_times -= 1
            return self.fault_mode
        return None


state = State()


def _view(rec: dict) -> dict:
    settled = (time.monotonic() - rec["created_at"]) >= state.settle_seconds
    return {
        "reference": rec["reference"],
        "idempotency_key": rec["idempotency_key"],
        "order_id": rec["order_id"],
        "amount_minor": rec["amount_minor"],
        "currency": rec["currency"],
        "status": "succeeded" if settled else "processing",
    }


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, {"error_code": code, "message": message})


# ---------------- provider API ----------------


@app.post("/refunds")
async def create_refund(
    body: RefundRequest,
    response: Response,
    idempotency_key: str = Header(alias="Idempotency-Key", min_length=8),
) -> dict:
    fault = state.take_fault()

    if fault == "fail_before_accept":
        raise _error(503, "PROVIDER_UNAVAILABLE", "Temporary failure. Nothing was processed.")
    if fault == "reject":
        raise _error(422, "REFUND_REJECTED", "The provider refused this refund.")

    payload = body.model_dump()
    reference = state.by_key.get(idempotency_key)

    if reference is not None:
        rec = state.refunds[reference]
        same = all(rec[k] == payload[k] for k in ("order_id", "amount_minor", "currency"))
        if not same:
            raise _error(
                409,
                "IDEMPOTENCY_KEY_REUSED",
                "This key was already used with a different payload.",
            )
        response.status_code = 200
        response.headers["Idempotent-Replayed"] = "true"
    else:
        reference = f"prov_{uuid.uuid4().hex[:12]}"
        state.refunds[reference] = {
            "reference": reference,
            "idempotency_key": idempotency_key,
            "created_at": time.monotonic(),
            **payload,
        }
        state.by_key[idempotency_key] = reference
        response.status_code = 201

    if fault == "timeout_after_accept":
        # The refund is already stored above. We just go silent, like a lost response.
        await asyncio.sleep(state.fault_delay)

    return _view(state.refunds[reference])


@app.get("/refunds/by-key/{idempotency_key}")
def get_refund_by_key(idempotency_key: str) -> dict:
    reference = state.by_key.get(idempotency_key)
    if reference is None:
        raise _error(404, "NOT_FOUND", "No refund for this idempotency key.")
    return _view(state.refunds[reference])


@app.get("/refunds/{reference}")
def get_refund(reference: str) -> dict:
    rec = state.refunds.get(reference)
    if rec is None:
        raise _error(404, "NOT_FOUND", "No such refund.")
    return _view(rec)


# ---------------- admin API (test controls, not part of the provider contract) ----------------


@app.post("/admin/faults")
def set_fault(cfg: FaultConfig) -> dict:
    state.fault_mode, state.fault_times, state.fault_delay = cfg.mode, cfg.times, cfg.delay_seconds
    return cfg.model_dump()


@app.post("/admin/reset")
def reset(settle_seconds: float = 2.0) -> dict:
    state.reset(settle_seconds)
    return {"reset": True, "settle_seconds": settle_seconds}


@app.get("/admin/refunds")
def list_refunds() -> list[dict]:
    return [_view(r) for r in state.refunds.values()]
