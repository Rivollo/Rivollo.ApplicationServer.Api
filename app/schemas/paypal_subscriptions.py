"""Schemas for PayPal subscription checkout (customers outside India).

camelCase on the wire, like the USD and Razorpay subscription schemas the
portal's payment code already speaks.
"""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class _StrictCamelModel(BaseModel):
    """camelCase in — and nothing the server did not ask for. ``extra="forbid"``
    is what rejects a request naming its own amount, currency or plan id."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        str_strip_whitespace=True,
        extra="forbid",
    )


class _CamelModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel, populate_by_name=True, str_strip_whitespace=True
    )


class CreatePaypalSubscriptionRequest(_StrictCamelModel):
    """Everything the client is allowed to choose."""

    plan_code: str = Field(..., max_length=50, examples=["pro"])
    billing_interval: Literal["monthly", "yearly"] = "monthly"


class CreatePaypalSubscriptionResponse(_CamelModel):
    subscription_id: str = Field(..., description="PayPal subscription id (I-...).")
    approve_url: str = Field(..., description="Send the customer here to approve.")
    plan_code: str
    currency: Literal["USD"]
    billing_interval: Literal["monthly", "yearly"]
    full_amount: int = Field(..., description="List price in cents.")


class VerifyPaypalSubscriptionRequest(_StrictCamelModel):
    """The ``subscription_id`` PayPal appends to the return URL."""

    subscription_id: str = Field(
        ..., min_length=3, max_length=64, pattern=r"^[A-Za-z0-9-]+$", examples=["I-BW452GLLEP1G"]
    )


class VerifyPaypalSubscriptionResponse(_CamelModel):
    verified: bool
    status: Literal["active", "pending"] = Field(
        ..., description="'pending' = approved but not active yet; ask again shortly."
    )
    message: str
    plan: Optional[str] = None
    subscription_id: Optional[str] = None
    period_end: Optional[datetime] = None
