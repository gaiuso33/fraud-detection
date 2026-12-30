"""What the API accepts and returns."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Payment(BaseModel):
    """A payment to check. Only details known when the payment is requested."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": {"type": "TRANSFER", "amount": 1_500_000, "hour": 3}},
    )

    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: float = Field(ge=0, le=1e12, allow_inf_nan=False, description="Payment amount")
    hour: int = Field(ge=0, le=23, strict=True, description="Hour of the day, 0 to 23")


class Decision(BaseModel):
    """The model's assessment. A person should review the payment; nothing is blocked."""

    model_config = ConfigDict(protected_namespaces=())

    request_id: str
    fraud_probability: float
    expected_loss: float = Field(description="fraud_probability x amount")
    review: bool = Field(description="True when expected_loss reaches the review threshold")
    review_threshold: float | None = Field(description="null means nothing is sent for review")
    model_version: str


class Health(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok"]
    model_version: str


class Problem(BaseModel):
    field: str
    problem: str


class InvalidRequest(BaseModel):
    """What was wrong with the request, without the submitted values."""

    detail: list[Problem]
