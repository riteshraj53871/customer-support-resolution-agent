
"""Mock ticketing system (think Zendesk or Jira).

Run:  uvicorn mock_services.ticketing.app:app --port 9003

Updates carry a client-chosen update_id, so sending the same update twice is
harmless. That is what makes "retry only the ticket update" safe.
"""
import asyncio
from typing import Literal

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from mock_services.common import Faults

app = FastAPI(title="Mock Ticketing System")
faults = Faults()
tickets: dict[int, dict] = {}

TicketStatus = Literal[
    "open", "awaiting_customer", "awaiting_approval", "resolved", "escalated", "closed"
]


class UpdateIn(BaseModel):
    update_id: str = Field(min_length=8)
    status: TicketStatus
    note: str = Field(min_length=1, max_length=2000)


class FaultIn(BaseModel):
    mode: Literal["none", "unavailable", "timeout_after_accept"] = "none"
    times: int = Field(default=1, ge=0)
    delay_seconds: float = 3.0


def reset_state() -> None:
    tickets.clear()
    faults.clear()


def _view(t: dict, replayed: bool = False) -> dict:
    return {
        "ticket_id": t["ticket_id"],
        "status": t["status"],
        "update_count": len(t["updates"]),
        "replayed": replayed,
    }


@app.post("/tickets/{ticket_id}/updates")
async def add_update(ticket_id: int, body: UpdateIn, response: Response) -> dict:
    fault = faults.take()
    if fault == "unavailable":
        raise HTTPException(
            503,
            {"error_code": "TICKETING_UNAVAILABLE", "message": "Temporary failure. Nothing applied."},
        )

    # Mock convenience: an unknown ticket is created on first update.
    t = tickets.setdefault(ticket_id, {"ticket_id": ticket_id, "status": "open", "updates": []})
    replayed = any(u["update_id"] == body.update_id for u in t["updates"])
    if replayed:
        response.status_code = 200
    else:
        t["updates"].append(body.model_dump())
        t["status"] = body.status
        response.status_code = 201

    if fault == "timeout_after_accept":
        await asyncio.sleep(faults.delay)  # applied, but the response is "lost"

    return _view(t, replayed)


@app.get("/tickets/{ticket_id}")
def get_ticket(ticket_id: int) -> dict:
    t = tickets.get(ticket_id)
    if t is None:
        raise HTTPException(404, {"error_code": "NOT_FOUND", "message": "No such ticket."})
    return {**_view(t), "notes": [u["note"] for u in t["updates"]]}


# ---------------- admin API (test controls) ----------------


@app.post("/admin/faults")
def set_fault(cfg: FaultIn) -> dict:
    faults.set(cfg.mode, cfg.times, cfg.delay_seconds)
    return cfg.model_dump()


@app.post("/admin/reset")
def reset() -> dict:
    reset_state()
    return {"reset": True}
