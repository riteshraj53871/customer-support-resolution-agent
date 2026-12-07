
"""Mock shipping provider.

Run:  uvicorn mock_services.shipping.app:app --port 9002
"""
import asyncio
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from mock_services.common import Faults

app = FastAPI(title="Mock Shipping Provider")
faults = Faults()

ShipmentStatus = Literal["label_created", "in_transit", "out_for_delivery", "delayed", "delivered"]


class ShipmentIn(BaseModel):
    order_id: int
    carrier: str = "MockExpress"
    tracking_number: str = ""
    status: ShipmentStatus
    last_update: str = ""


class FaultIn(BaseModel):
    mode: Literal["none", "unavailable", "slow"] = "none"
    times: int = Field(default=1, ge=0)
    delay_seconds: float = 3.0


def _defaults() -> dict[int, dict]:
    # Matches scripts/seed_data.py: order 8 is still shipping, the others were delivered.
    out = {}
    for oid in range(1, 11):
        if oid == 8:
            status, note = "in_transit", "Departed regional hub"
        else:
            status, note = "delivered", "Delivered to recipient"
        out[oid] = {
            "order_id": oid,
            "carrier": "MockExpress",
            "tracking_number": f"MX{oid:04d}",
            "status": status,
            "last_update": note,
        }
    return out


shipments: dict[int, dict] = _defaults()


def reset_state() -> None:
    shipments.clear()
    shipments.update(_defaults())
    faults.clear()


@app.get("/shipments/{order_id}")
async def get_shipment(order_id: int) -> dict:
    fault = faults.take()
    if fault == "unavailable":
        raise HTTPException(
            503, {"error_code": "SHIPPING_UNAVAILABLE", "message": "Temporary failure."}
        )
    if fault == "slow":
        await asyncio.sleep(faults.delay)
    shipment = shipments.get(order_id)
    if shipment is None:
        raise HTTPException(404, {"error_code": "NOT_FOUND", "message": "No shipment for this order."})
    return shipment


# ---------------- admin API (test controls) ----------------


@app.post("/admin/shipments")
def upsert_shipment(body: ShipmentIn) -> dict:
    shipments[body.order_id] = body.model_dump()
    return shipments[body.order_id]


@app.post("/admin/faults")
def set_fault(cfg: FaultIn) -> dict:
    faults.set(cfg.mode, cfg.times, cfg.delay_seconds)
    return cfg.model_dump()


@app.post("/admin/reset")
def reset() -> dict:
    reset_state()
    return {"reset": True}
