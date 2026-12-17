"""PayPal subscriptions for customers outside India (USD_GATEWAY=paypal).

The flow, start to finish:

    1. POST /paypal-subscriptions/create   we create the subscription at PayPal
                                           from the tier's PayPal plan and hand
                                           back PayPal's approval URL
    2. the customer approves at PayPal     PayPal sends them back to the portal
                                           with ?subscription_id=I-...
    3. POST /paypal-subscriptions/verify   we ask PayPal for that subscription
                                           and, once it is ACTIVE, grant the plan
    4. webhooks                            renewals, failures and cancellations
                                           (paypal_webhook_service)

What is shared with the Razorpay USD path, deliberately: the USD price rows,
the currency lock, the India rule, the running-subscription guard, and the
licence written by usd_entitlement.upsert_usd_license — so a PayPal customer
gets exactly the entitlement a Razorpay USD customer would.

What differs: there is no signature to check on return. The browser only
brings back a subscription id, which proves nothing, so verify reads the
subscription's state from PayPal itself and grants nothing PayPal does not
confirm. And PayPal has no cancel-at-cycle-end: a cancellation stops billing
at once, so the period the customer already paid for is kept on our side
(cancel_at_period_end) and ended by the expiry job.

A PayPal subscription we hold no row for (the customer started checkout twice
and approved the older attempt, whose row the newer one took over) is never
ignored: it is either adopted for its user or, when that user is already
paying for another subscription, cancelled at PayPal. See
adopt_paypal_subscription.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import quote

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import settings
from app.core.geo import USD, is_india
from app.integrations.paypal import client as paypal
from app.integrations.paypal.client import PayPalError
from app.models.license_assignment import LicenseAssignment
from app.models.plan import Plan, PlanFeature, PlanPrice
from app.models.subscription import Subscription
from app.models.subscription_enums import LicenseStatus, SubscriptionStatus
from app.services.usd_entitlement import feature_limits, upsert_usd_license
from app.utils.money import to_minor_units

_logger = logging.getLogger("rivollo.paypal_subscription_service")

# PayPal subscription statuses.
PP_ACTIVE = "ACTIVE"
PP_AWAITING = ("APPROVAL_PENDING", "APPROVED")

GATEWAY_NOT_AVAILABLE_DETAIL = "PayPal checkout is not available."
GATEWAY_ERROR_DETAIL = "Payment gateway error. Please try again later."


def _require_paypal() -> None:
    """404 unless this environment sells USD through PayPal; 503 when it does
    but has no credentials."""
    if settings.usd_gateway() != "paypal":
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=GATEWAY_NOT_AVAILABLE_DETAIL)
    if not paypal.is_configured():
        _logger.error("PayPal credentials are not configured in settings.")
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Payment gateway is not configured. Contact support.",
        )


async def get_paypal_subscription(
    db: AsyncSession,
    paypal_subscription_id: str,
    *,
    user_id: Optional[uuid.UUID] = None,
    refresh: bool = False,
) -> Optional[Subscription]:
    """Our row for a PayPal subscription, with the plan and its features
    loaded (callers read them; a lazy load on an async session raises).

    ``refresh`` reloads a row this session already holds — needed after its
    plan was changed, so the plan relationship is not the stale one."""
    stmt = (
        select(Subscription)
        .where(Subscription.paypal_subscription_id == paypal_subscription_id)
        .options(
            selectinload(Subscription.plan)
            .selectinload(Plan.plan_features)
            .selectinload(PlanFeature.feature)
        )
        .order_by(Subscription.created_date.desc())
        .limit(1)
    )
    if user_id is not None:
        stmt = stmt.where(Subscription.user_id == user_id)
    if refresh:
        stmt = stmt.execution_options(populate_existing=True)
    result = await db.execute(stmt)
    return result.scalars().first()


def period_from_gateway(entity: dict) -> tuple[Optional[datetime], Optional[datetime]]:
    """The paid period PayPal reports: from the last payment (or the start)
    to the next billing time. Either may be None."""
    billing = entity.get("billing_info") or {}
    last_payment = billing.get("last_payment") or {}
    start = paypal.parse_time(last_payment.get("time")) or paypal.parse_time(
        entity.get("start_time")
    )
    end = paypal.parse_time(billing.get("next_billing_time"))
    return start, end


async def grant_from_gateway(
    db: AsyncSession, subscription: Subscription, entity: dict, *, reset_usage: bool
) -> None:
    """Make ``subscription`` ACTIVE for the period PayPal reports and write its
    licence. Does not commit."""
    now = datetime.now(timezone.utc)
    start, end = period_from_gateway(entity)

    subscription.status = SubscriptionStatus.ACTIVE
    subscription.current_period_start = start or subscription.current_period_start or now
    if end is not None:
        # Absent on a subscription that will not bill again; keep what we have.
        subscription.current_period_end = end
    subscription.updated_date = now

    await upsert_usd_license(
        db,
        subscription=subscription,
        limits=feature_limits(subscription),
        reset_usage=reset_usage,
    )


async def revoke_license(db: AsyncSession, subscription: Subscription) -> None:
    result = await db.execute(
        select(LicenseAssignment).where(
            LicenseAssignment.subscription_id == subscription.id,
            LicenseAssignment.user_id == subscription.user_id,
        )
    )
    for license_obj in result.scalars():
        license_obj.status = LicenseStatus.REVOKED


def _return_urls(plan_code: str, billing_interval: str) -> tuple[str, str]:
    """Where PayPal sends the customer after approving / after backing out.
    PayPal appends ?subscription_id=...&ba_token=...&token=... to both."""
    base = settings.FRONTEND_URL.rstrip("/")
    plan = quote(plan_code, safe="")
    return (
        f"{base}/subscription/paypal-return?plan={plan}",
        f"{base}/subscription/{plan}?interval={quote(billing_interval, safe='')}"
        "&paypal=cancelled",
    )


def user_of(entity: dict) -> Optional[uuid.UUID]:
    """The user a PayPal subscription was created for (its ``custom_id``)."""
    try:
        return uuid.UUID(str(entity.get("custom_id")))
    except (TypeError, ValueError):
        return None


async def _pending_row(db: AsyncSession, user_id: uuid.UUID) -> Optional[Subscription]:
    """The user's latest abandoned checkout (PENDING), locked, if any."""
    result = await db.execute(
        select(Subscription)
        .where(
            Subscription.user_id == user_id,
            Subscription.status == SubscriptionStatus.PENDING,
        )
        .order_by(Subscription.created_date.desc())
        .limit(1)
        .with_for_update()
    )
    return result.scalars().first()


def _point_at_paypal(
    subscription: Subscription,
    *,
    plan_id: uuid.UUID,
    paypal_subscription_id: str,
    billing_interval: str,
    full_amount: int,
    billing_country: Optional[str],
) -> None:
    """Make ``subscription`` describe one PayPal subscription, resetting every
    gateway-specific field so a recycled row cannot carry a previous attempt's
    values — least of all a Razorpay id, which would send this subscription's
    cancel and expiry checks to the wrong gateway."""
    subscription.plan_id = plan_id
    subscription.paypal_subscription_id = paypal_subscription_id
    subscription.razorpay_subscription_id = None
    subscription.razorpay_customer_id = None
    subscription.billing_interval = billing_interval
    subscription.currency = USD
    subscription.billing_country = billing_country
    subscription.full_amount = full_amount
    subscription.current_period_start = None
    subscription.current_period_end = None
    subscription.cancel_at_period_end = False
    subscription.offer_id = None
    subscription.promo_code = None
    subscription.upfront_amount = None
    subscription.start_at = None
    subscription.promo_period_active = False


# Outcomes of adopt_paypal_subscription.
ADOPTED = "adopted"
DUPLICATE = "duplicate"
NOT_ADOPTABLE = "not_adoptable"

DUPLICATE_DETAIL = (
    "You already have an active subscription, so this second PayPal "
    "subscription has been cancelled and will not bill again. If PayPal charged "
    "you for it, contact support for a refund."
)


async def adopt_paypal_subscription(
    db: AsyncSession, entity: dict
) -> tuple[Optional[Subscription], str]:
    """Give a PayPal subscription we hold no row for a row — or stop it.

    How it happens: checkout was started twice (two tabs, or back and retry).
    The second start takes over the first one's PENDING row, so if the customer
    approves the first attempt, PayPal bills a subscription nothing points to.

    - Its user already pays for another subscription: this one is a duplicate.
      An ACTIVE one is cancelled at PayPal (one still awaiting approval cannot
      be, and is cancelled when its activation arrives). Its first charge has
      already been taken and is logged for a manual refund.
    - Otherwise it is adopted: the user's PENDING row (or a new one) is pointed
      at it, with the plan and price PayPal is actually charging.

    Flushes, does not commit. Raises PayPalError if the cancel call fails.
    """
    # Imported here for the same reason as in create_paypal_subscription.
    from app.services.subscription_guard import get_blocking_subscription

    paypal_subscription_id = entity.get("id")
    user_id = user_of(entity)
    gateway_status = entity.get("status")
    if (
        not paypal_subscription_id
        or user_id is None
        or (gateway_status != PP_ACTIVE and gateway_status not in PP_AWAITING)
    ):
        # Nobody to give it to, or it is already over at PayPal.
        return None, NOT_ADOPTABLE

    blocking = await get_blocking_subscription(db, user_id)
    if blocking is not None and blocking.paypal_subscription_id != paypal_subscription_id:
        if gateway_status == PP_ACTIVE:
            await paypal.cancel_subscription(
                paypal_subscription_id, "Duplicate: the customer already has an active plan"
            )
            _logger.error(
                "Cancelled duplicate PayPal subscription %s for user %s (already "
                "subscribed via %s). Its first payment was taken: REFUND IT in PayPal.",
                paypal_subscription_id,
                user_id,
                blocking.paypal_subscription_id or blocking.razorpay_subscription_id,
            )
        return None, DUPLICATE

    # The plan and price PayPal is charging, not whatever the row last held.
    price_result = await db.execute(
        select(PlanPrice).where(
            PlanPrice.paypal_plan_id == entity.get("plan_id"),
            PlanPrice.currency == USD,
        )
    )
    plan_price = price_result.scalars().first()
    if plan_price is None:
        _logger.error(
            "PayPal subscription %s for user %s uses PayPal plan %s, which no USD "
            "price row has; it cannot be adopted.",
            paypal_subscription_id,
            user_id,
            entity.get("plan_id"),
        )
        return None, NOT_ADOPTABLE

    now = datetime.now(timezone.utc)
    subscription = await _pending_row(db, user_id)
    if subscription is None:
        subscription = Subscription(
            user_id=user_id,
            plan_id=plan_price.plan_id,
            status=SubscriptionStatus.PENDING,
            seats_purchased=1,
            created_by=user_id,
        )
        db.add(subscription)
    else:
        subscription.updated_by = user_id
        subscription.updated_date = now
    _point_at_paypal(
        subscription,
        plan_id=plan_price.plan_id,
        paypal_subscription_id=paypal_subscription_id,
        billing_interval=plan_price.billing_interval,
        full_amount=to_minor_units(plan_price.price_inr, USD),
        billing_country=getattr(subscription, "billing_country", None),
    )
    await db.flush()
    _logger.warning(
        "Adopted PayPal subscription %s for user %s (no row pointed to it).",
        paypal_subscription_id,
        user_id,
    )
    return (
        await get_paypal_subscription(db, paypal_subscription_id, refresh=True),
        ADOPTED,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Create
# ─────────────────────────────────────────────────────────────────────────────


async def create_paypal_subscription(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    plan_code: str,
    billing_interval: str,
    checkout_country: Optional[str] = None,
) -> dict[str, Any]:
    """Create a PayPal subscription and return where to approve it.

    ``checkout_country`` must come from Cloudflare's own header, never from a
    header a caller could set.
    """
    _require_paypal()

    # Imported here: usd_subscription_service and subscription_guard pull in
    # the rest of the billing services, which this module must not need at
    # import time.
    from app.services.subscription_guard import (
        ALREADY_SUBSCRIBED_DETAIL,
        get_blocking_subscription,
    )
    from app.services.usd_subscription_service import (
        _assert_currency_not_locked_to_inr,
        _load_usd_plan,
    )

    # A running paid subscription is never replaced by a new checkout.
    if await get_blocking_subscription(db, user_id) is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=ALREADY_SUBSCRIBED_DETAIL)

    # India never bills in USD (RBI: domestic transactions in INR).
    if is_india(checkout_country):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, detail="Customers in India are billed in INR."
        )
    await _assert_currency_not_locked_to_inr(db, user_id)

    # Price and PayPal plan are resolved here, never taken from the client.
    plan, plan_price = await _load_usd_plan(
        db, plan_code, billing_interval, plan_id_field="paypal_plan_id"
    )
    full_amount = to_minor_units(plan_price.price_inr, USD)
    return_url, cancel_url = _return_urls(plan_code, billing_interval)

    try:
        entity = await paypal.create_subscription(
            plan_id=plan_price.paypal_plan_id,
            custom_id=str(user_id),
            return_url=return_url,
            cancel_url=cancel_url,
            request_id=str(uuid.uuid4()),
        )
    except PayPalError as exc:
        _logger.error("PayPal subscription creation failed: %s", exc.detail)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail=GATEWAY_ERROR_DETAIL) from exc

    paypal_subscription_id = entity.get("id")
    approval_url = paypal.approve_url(entity)
    if not paypal_subscription_id or not approval_url:
        _logger.error("PayPal returned a subscription without an id or approval link.")
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail=GATEWAY_ERROR_DETAIL)

    # Persist before the customer leaves for PayPal, so the return and the
    # webhooks have a row to find. Only an abandoned attempt (PENDING) is
    # recycled — never a row that was paid for.
    # If this takes over the row of an earlier attempt that the customer then
    # approves anyway, adopt_paypal_subscription picks that one up.
    now = datetime.now(timezone.utc)
    subscription = await _pending_row(db, user_id)
    if subscription is None:
        subscription = Subscription(
            user_id=user_id,
            plan_id=plan.id,
            status=SubscriptionStatus.PENDING,
            seats_purchased=1,
            created_by=user_id,
        )
        db.add(subscription)
    else:
        subscription.updated_by = user_id
        subscription.updated_date = now

    _point_at_paypal(
        subscription,
        plan_id=plan.id,
        paypal_subscription_id=paypal_subscription_id,
        billing_interval=billing_interval,
        full_amount=full_amount,
        billing_country=checkout_country,
    )

    await db.commit()

    _logger.info(
        "PayPal subscription created: pp_sub_id=%s user=%s plan=%s interval=%s amount=%s",
        paypal_subscription_id,
        user_id,
        plan_code,
        billing_interval,
        full_amount,
    )
    return {
        "subscriptionId": paypal_subscription_id,
        "approveUrl": approval_url,
        "planCode": plan_code,
        "currency": USD,
        "billingInterval": billing_interval,
        "fullAmount": full_amount,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Verify (the customer is back from PayPal)
# ─────────────────────────────────────────────────────────────────────────────


async def verify_paypal_subscription(
    db: AsyncSession, *, user_id: uuid.UUID, paypal_subscription_id: str
) -> dict[str, Any]:
    """Activate a subscription the customer has approved — on PayPal's word,
    not the browser's.

    ``verified`` is False with ``status: "pending"`` while PayPal has the
    approval but has not activated the subscription yet (usually seconds); the
    portal asks again. Usage counters are not reset here: this endpoint can be
    replayed, and a new period is the webhook's job.
    """
    _require_paypal()

    try:
        entity = await paypal.get_subscription(paypal_subscription_id)
    except PayPalError as exc:
        _logger.error("PayPal subscription lookup failed: %s", exc.detail)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail=GATEWAY_ERROR_DETAIL) from exc
    if entity is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, detail="Subscription not found at PayPal."
        )

    # The id was created for this user; PayPal echoes that back.
    if entity.get("custom_id") != str(user_id):
        _logger.warning(
            "PayPal subscription %s does not belong to user %s", paypal_subscription_id, user_id
        )
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, detail="Subscription not found for this user."
        )

    subscription = await get_paypal_subscription(db, paypal_subscription_id, user_id=user_id)
    if subscription is None:
        # This user's, but no row points to it: an earlier checkout attempt
        # they approved after starting another one.
        try:
            subscription, outcome = await adopt_paypal_subscription(db, entity)
        except PayPalError as exc:
            _logger.error("PayPal duplicate cancel failed: %s", exc.detail)
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY, detail=GATEWAY_ERROR_DETAIL
            ) from exc
        await db.commit()
        if outcome == DUPLICATE:
            raise HTTPException(status.HTTP_409_CONFLICT, detail=DUPLICATE_DETAIL)
        if subscription is None:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND, detail="Subscription not found for this user."
            )

    if subscription.status == SubscriptionStatus.CANCELED:
        # Never re-grant a subscription that has been ended on our side.
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail="This subscription has been cancelled. Please start again.",
        )

    gateway_status = entity.get("status")
    plan_code = subscription.plan.code if subscription.plan else "pro"

    if gateway_status in PP_AWAITING:
        return {
            "verified": False,
            "status": "pending",
            "message": "PayPal is still confirming your subscription.",
            "plan": plan_code,
            "subscriptionId": str(subscription.id),
        }
    if gateway_status != PP_ACTIVE:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail="This PayPal subscription is not active. Please start again.",
        )

    await grant_from_gateway(db, subscription, entity, reset_usage=False)
    await db.commit()

    _logger.info(
        "PayPal subscription verified: pp_sub_id=%s user=%s", paypal_subscription_id, user_id
    )
    return {
        "verified": True,
        "status": "active",
        "message": "Payment verified. Your subscription is now active!",
        "plan": plan_code,
        "subscriptionId": str(subscription.id),
        "periodEnd": subscription.current_period_end,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Cancel (called from cancel_subscription for a PayPal-billed subscription)
# ─────────────────────────────────────────────────────────────────────────────


async def cancel_paypal_subscription(
    db: AsyncSession,
    *,
    subscription: Subscription,
    user_id: uuid.UUID,
    cancel_at_cycle_end: bool = True,
) -> dict[str, Any]:
    """Stop PayPal billing. Returns the same shape as the Razorpay cancel.

    PayPal cancels at once whichever way the customer asked, because it has no
    cycle-end option. The difference is only on our side: at cycle end the
    customer keeps the period they paid for; immediately, access ends now.
    """
    if not paypal.is_configured():
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Payment gateway is not configured. Contact support.",
        )

    if subscription.cancel_at_period_end and cancel_at_cycle_end:
        return {
            "cancelled": True,
            "message": (
                "Subscription is already scheduled to cancel at the end of the "
                "current billing period."
            ),
            "accessUntil": subscription.current_period_end,
        }

    paypal_subscription_id = subscription.paypal_subscription_id
    try:
        await paypal.cancel_subscription(paypal_subscription_id, "Cancelled by customer")
    except PayPalError as exc:
        # 422 = PayPal already has it cancelled (e.g. the customer cancelled
        # inside PayPal first). The outcome they asked for already holds.
        if exc.status_code != 422:
            _logger.error(
                "PayPal cancel failed: %s (pp_sub_id=%s)", exc.detail, paypal_subscription_id
            )
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY, detail=GATEWAY_ERROR_DETAIL
            ) from exc

    now = datetime.now(timezone.utc)
    access_until = subscription.current_period_end if cancel_at_cycle_end else now
    if not cancel_at_cycle_end:
        subscription.status = SubscriptionStatus.CANCELED
        subscription.current_period_end = now
        await revoke_license(db, subscription)
    subscription.cancel_at_period_end = True
    subscription.updated_by = user_id
    subscription.updated_date = now
    await db.commit()

    _logger.info(
        "PayPal subscription cancelled: pp_sub_id=%s user=%s cancel_at_cycle_end=%s",
        paypal_subscription_id,
        user_id,
        cancel_at_cycle_end,
    )
    return {
        "cancelled": True,
        "message": (
            "Subscription will be cancelled at the end of the current billing period."
            if cancel_at_cycle_end
            else "Subscription cancelled immediately."
        ),
        "accessUntil": access_until,
    }
