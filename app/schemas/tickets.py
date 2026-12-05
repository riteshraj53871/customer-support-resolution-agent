
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TicketCreate(BaseModel):
    order_id: int | None = None
    # Provisional: the LLM classifier will set this later (Week 2).
    category: Literal["order_status", "refund_request", "damaged_item"]
    message: str = Field(min_length=1, max_length=2000)


class TicketOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    order_id: int | None
    category: str
    status: str
    summary: str
    created_at: datetime


class EligibilityOut(BaseModel):
    order_id: int
    decision: str
    reason_code: str
    refundable_amount_minor: int
    message: str
