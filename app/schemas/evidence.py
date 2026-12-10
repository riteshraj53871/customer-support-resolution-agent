from pydantic import BaseModel, ConfigDict, Field


class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    statement: str = Field(min_length=1, max_length=300)
    evidence_refs: list[str] = Field(min_length=1, max_length=6)


class EvidenceSummary(BaseModel):
    """What the investigation agent must return. Anything else is rejected."""

    model_config = ConfigDict(extra="forbid")

    order_id: int | None
    complaint_summary: str = Field(min_length=1, max_length=400)
    facts: list[Fact] = Field(max_length=12)
    missing_information: list[str] = Field(max_length=5)
    suspicious_instructions_seen: bool = False
