from pydantic import BaseModel


class ShipmentOut(BaseModel):
    order_id: int
    carrier: str
    tracking_number: str
    status: str
    last_update: str
