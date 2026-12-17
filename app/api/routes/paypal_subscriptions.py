"""PayPal subscription routes — checkout for customers outside India when
USD_GATEWAY=paypal.

    POST /paypal-subscriptions/create    start: returns PayPal's approval URL
    POST /paypal-subscriptions/verify    the customer is back: activate
    POST /paypal-subscriptions/webhook   called by PayPal

Cancelling is not here: POST /razorpay-subscriptions/cancel finds the user's
running subscription and cancels it at whichever gateway bills it, so the
portal has one cancel call.
"""

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from app.api.deps import DB, CurrentUser
from app.core.geo import resolve_checkout_country
from app.schemas.paypal_subscriptions import (
    CreatePaypalSubscriptionRequest,
    CreatePaypalSubscriptionResponse,
    VerifyPaypalSubscriptionRequest,
    VerifyPaypalSubscriptionResponse,
)
from app.services.paypal_subscription_service import (
    create_paypal_subscription,
    verify_paypal_subscription,
)
from app.services.paypal_webhook_service import handle_paypal_webhook
from app.utils.envelopes import api_success

router = APIRouter(prefix="/paypal-subscriptions", tags=["paypal-subscriptions"])


@router.post("/create", response_model=dict, status_code=status.HTTP_201_CREATED)
async def create_paypal_sub(
    body: CreatePaypalSubscriptionRequest,
    request: Request,
    current_user: CurrentUser,
    db: DB,
) -> dict:
    """Create a PayPal subscription for the signed-in user. The price and the
    PayPal plan are resolved from the tier and interval, never from the client."""
    result = await create_paypal_subscription(
        db,
        user_id=current_user.id,
        plan_code=body.plan_code,
        billing_interval=body.billing_interval,
        # Cloudflare's header only — never a forwarded country.
        checkout_country=resolve_checkout_country(request),
    )
    response = CreatePaypalSubscriptionResponse(
        subscription_id=result["subscriptionId"],
        approve_url=result["approveUrl"],
        plan_code=result["planCode"],
        currency=result["currency"],
        billing_interval=result["billingInterval"],
        full_amount=result["fullAmount"],
    )
    return api_success(response.model_dump(by_alias=True))


@router.post("/verify", response_model=dict)
async def verify_paypal_sub(
    body: VerifyPaypalSubscriptionRequest,
    current_user: CurrentUser,
    db: DB,
) -> dict:
    """Activate a subscription the customer approved at PayPal. Its state is
    read from PayPal; the id from the browser is only a lookup key."""
    result = await verify_paypal_subscription(
        db, user_id=current_user.id, paypal_subscription_id=body.subscription_id
    )
    response = VerifyPaypalSubscriptionResponse(
        verified=result["verified"],
        status=result["status"],
        message=result["message"],
        plan=result.get("plan"),
        subscription_id=result.get("subscriptionId"),
        period_end=result.get("periodEnd"),
    )
    return api_success(response.model_dump(by_alias=True, exclude_none=True))


@router.post("/webhook", include_in_schema=True)
async def paypal_webhook(request: Request, db: DB) -> JSONResponse:
    """Called by PayPal, not the frontend. Verified with PayPal before use.
    Answers 5xx on a transient failure so PayPal redelivers."""
    status_code, body = await handle_paypal_webhook(
        db, headers=dict(request.headers), payload_bytes=await request.body()
    )
    return JSONResponse(status_code=status_code, content=body)
