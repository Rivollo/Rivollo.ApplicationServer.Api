"""Razorpay Subscription Service — create, verify, cancel recurring subscriptions.

Architecture:
    - Uses httpx directly to call Razorpay REST API (no SDK needed).
    - create_subscription: creates a Razorpay subscription with optional offer_id.
    - verify_subscription: verifies HMAC signature after checkout.
    - cancel_subscription: cancels via Razorpay API.
    - All database operations committed in the route layer.

Security:
    - Amount is NEVER taken from frontend — plan price is on Razorpay's side.
    - HMAC-SHA256 signature verification for payment authenticity.
    - Promo/offer handling is fully managed by Razorpay — no DB storage needed.
"""

import hashlib
import hmac

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
from fastapi import HTTPException, status
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import settings
from app.models.license_assignment import LicenseAssignment
from app.models.plan import Plan, PlanFeature , PlanPrice
from app.models.subscription import Subscription
from app.models.subscription_enums import LicenseStatus, SubscriptionStatus

_logger = logging.getLogger("rivollo.razorpay_subscription_service")




# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────


def _as_utc(value: datetime) -> datetime:
    """Return `value` as tz-aware UTC.

    asyncpg hands back tz-aware datetimes, but rows written before the column
    was timezone-aware — and anything constructed in a test — may be naive.
    Comparing a naive datetime against an aware one raises TypeError, and the
    comparison here decides which cancellation flag Razorpay receives, so it
    fails closed rather than crashing mid-cancellation.
    """
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _check_credentials() -> None:
    """Raise 503 if Razorpay credentials are not configured."""
    if not settings.RAZORPAY_KEY_ID or not settings.RAZORPAY_KEY_SECRET:
        _logger.error("Razorpay credentials are not configured in settings.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Payment gateway is not configured. Contact support.",
        )


def _verify_subscription_signature(
    razorpay_payment_id: str,
    razorpay_subscription_id: str,
    razorpay_signature: str,
) -> bool:
    """Verify Razorpay subscription HMAC-SHA256 signature.

    For subscriptions, Razorpay signs: "{payment_id}|{subscription_id}"
    (different from orders which sign: "{order_id}|{payment_id}")
    """
    msg = f"{razorpay_payment_id}|{razorpay_subscription_id}"
    expected = hmac.new(
        key=settings.RAZORPAY_KEY_SECRET.encode("utf-8"),
        msg=msg.encode("utf-8"),
        digestmod=hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, razorpay_signature)


async def _get_plan_with_features(
    db: AsyncSession, plan_code: str, billing_interval: str = "monthly"
) -> tuple[Plan, PlanPrice, dict]:
    """Fetch plan with features and the specific interval pricing."""

    # Load plan + features
    plan_result = await db.execute(
        select(Plan)
        .where(Plan.code == plan_code, Plan.isactive == True)
        .options(selectinload(Plan.plan_features).selectinload(PlanFeature.feature))
    )
    plan = plan_result.scalar_one_or_none()
    if plan is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Plan '{plan_code}' not found or is no longer active.",
        )

    # Load pricing for the requested interval
    price_result = await db.execute(
        select(PlanPrice).where(
            PlanPrice.plan_id == plan.id,
            PlanPrice.billing_interval == billing_interval,
            # tbl_plan_prices holds one row per currency since USD support was
            # added. Without this filter the query matches both rows and
            # scalar_one_or_none() below raises MultipleResultsFound — which
            # would break every rupee checkout for the plan, not just misprice
            # it. This is the only line of the INR path the merge required.
            PlanPrice.currency == "INR",
            PlanPrice.isactive == True,
        )
    )
    plan_price = price_result.scalar_one_or_none()
    if plan_price is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Plan '{plan_code}' is not available for {billing_interval} billing.",
        )

    limits = {}
    for pf in plan.plan_features:
        if pf.feature and pf.limit_value is not None:
            limits[pf.feature.code] = pf.limit_value

    return plan, plan_price, limits


async def _sync_subscription_license(
    db: AsyncSession,
    *,
    subscription: Subscription,
    user_id: uuid.UUID,
) -> None:
    """Provision the paid subscription license immediately after verification."""
    if not subscription.plan:
        return

    _, plan_price, limits = await _get_plan_with_features(
        db,
        subscription.plan.code,
        subscription.billing_interval or "monthly",
    )

    other_active_licenses = await db.execute(
        select(LicenseAssignment).where(
            LicenseAssignment.user_id == user_id,
            LicenseAssignment.status == LicenseStatus.ACTIVE,
            LicenseAssignment.subscription_id != subscription.id,
        )
    )
    for license_obj in other_active_licenses.scalars():
        license_obj.status = LicenseStatus.REVOKED

    existing_license_result = await db.execute(
        select(LicenseAssignment).where(
            LicenseAssignment.subscription_id == subscription.id,
            LicenseAssignment.user_id == user_id,
        )
    )
    license_obj = existing_license_result.scalar_one_or_none()

    if license_obj is None:
        db.add(
            LicenseAssignment(
                subscription_id=subscription.id,
                user_id=user_id,
                status=LicenseStatus.ACTIVE,
                limit_max_products=limits.get("max_products", 0),
                limit_max_ai_credits=plan_price.ai_credit_limit,
                limit_max_public_views=limits.get("max_public_views", 0),
                limit_max_galleries=limits.get("max_galleries", 0),
                usage_products=0,
                usage_ai_credits=0,
                usage_public_views=0,
                usage_galleries=0,
            )
        )
        return

    license_obj.status = LicenseStatus.ACTIVE
    license_obj.limit_max_products = limits.get("max_products", 0)
    license_obj.limit_max_ai_credits = plan_price.ai_credit_limit
    license_obj.limit_max_public_views = limits.get("max_public_views", 0)
    license_obj.limit_max_galleries = limits.get("max_galleries", 0)

    # Usage counters are deliberately NOT reset here.
    #
    # This runs from verify_subscription, which is driven by the three
    # checkout-callback values the customer's browser receives. Those values are
    # static and the customer keeps them, and the signature over
    # "{payment_id}|{subscription_id}" stays valid forever, so the endpoint can
    # be replayed at will — it even documents itself as safe to call repeatedly.
    # Resetting quotas here therefore let any customer refill their own AI
    # credits on demand, mid-period, as often as they liked.
    #
    # Nothing is lost by removing it: a brand-new licence is created above with
    # counters already at zero, and a genuine new billing period is reset by
    # _upsert_license(reset_usage=True) from the subscription.activated and
    # subscription.charged webhooks. That matches what this module's docstring
    # already says — period concerns belong to the webhook, not to verify.


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────


async def create_subscription(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    plan_code: str,
    billing_interval: str = "monthly",
    offer_id: Optional[str] = None,
) -> dict[str, Any]:
    """Create a Razorpay subscription for the user.

    Flow:
        1. Validate plan_code and get razorpay_plan_id from DB
        2. Call Razorpay API to create subscription (with offer_id if provided)
        3. Razorpay validates the offer — if invalid, returns an error
        4. Save subscription row in DB
        5. Return subscription_id and key_id for frontend checkout
    """
    _check_credentials()

    # A running paid subscription must never be overwritten. This function
    # reuses the user's latest subscription row, so a second checkout used to
    # replace the live row's plan, status and Razorpay id before any payment:
    # the customer showed as Free, and the original Razorpay subscription kept
    # charging with its webhooks no longer matching any row. The portal hides
    # the plans from such a customer; this is the server-side lock.
    from app.services.subscription_guard import (
        ALREADY_SUBSCRIBED_DETAIL,
        get_blocking_subscription,
    )

    if await get_blocking_subscription(db, user_id) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=ALREADY_SUBSCRIBED_DETAIL,
        )

    # ── 1. Get plan from DB ──────────────────────────────────────────────────
    plan, plan_price, _ = await _get_plan_with_features(db, plan_code, billing_interval)
    razorpay_plan_id = plan_price.razorpay_plan_id
    if not razorpay_plan_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Plan '{plan_code}' is not configured for {billing_interval} billing.",
        )


    payload: dict[str, Any] = {
    "plan_id": razorpay_plan_id,
    "total_count": plan_price.total_count,
    "customer_notify": 1,
    "notes": {
        "user_id": str(user_id),
        "plan_code": plan_code,
        "billing_interval": billing_interval,
    },
}


    if offer_id:
        payload["offer_id"] = offer_id

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                f"{settings.RAZORPAY_BASE_URL}/subscriptions",
                json=payload,
                auth=(settings.RAZORPAY_KEY_ID, settings.RAZORPAY_KEY_SECRET),
            )

        if response.status_code == 400:
            error_detail = (
                response.json().get("error", {}).get("description", "Bad request")
            )
            _logger.warning("Razorpay subscription creation bad request: %s", error_detail)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Razorpay rejected the request: {error_detail}",
            )

        if response.status_code == 401:
            _logger.error("Razorpay auth failed — check KEY_ID and KEY_SECRET.")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Payment gateway authentication failed. Contact support.",
            )

        response.raise_for_status()
        rz_sub = response.json()

    except HTTPException:
        raise
    except Exception as exc:
        _logger.exception("Razorpay subscription creation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Payment gateway error. Please try again later.",
        )

    rz_subscription_id = rz_sub["id"]
    rz_customer_id = rz_sub.get("customer_id")
    rz_status = rz_sub.get("status", "created")
    rz_short_url = rz_sub.get("short_url")

    # ── 3. Save subscription row in DB ────────────────────────────────────────
    now = datetime.now(timezone.utc)

    # Check for existing subscription for this user
    existing_result = await db.execute(
        select(Subscription)
        .where(Subscription.user_id == user_id)
        .order_by(Subscription.created_date.desc())
        .limit(1)
    )
    existing_sub = existing_result.scalar_one_or_none()

    if existing_sub is not None:
        # Update existing subscription row — keep status PENDING until payment is verified
        existing_sub.plan_id = plan.id
        existing_sub.status = SubscriptionStatus.PENDING
        existing_sub.razorpay_subscription_id = rz_subscription_id
        existing_sub.razorpay_customer_id = rz_customer_id
        existing_sub.billing_interval = billing_interval
        existing_sub.offer_id = offer_id
        existing_sub.updated_by = user_id
        existing_sub.updated_date = now
        subscription = existing_sub
    else:
        # Create new subscription row — PENDING until payment is verified
        subscription = Subscription(
            user_id=user_id,
            plan_id=plan.id,
            status=SubscriptionStatus.PENDING,
            seats_purchased=1,
            razorpay_subscription_id=rz_subscription_id,
            razorpay_customer_id=rz_customer_id,
            billing_interval=billing_interval,
            offer_id=offer_id,
            created_by=user_id,
        )
        db.add(subscription)
        await db.flush()
        await db.refresh(subscription)

    # NOTE: License and period dates are NOT set here.
    # They will be activated in verify_subscription() after payment confirmation.

    await db.commit()

    _logger.info(
        "Razorpay subscription created: rz_sub_id=%s user=%s plan=%s",
        rz_subscription_id,
        user_id,
        plan_code,
    )

    return {
        "subscriptionId": rz_subscription_id,
        "planCode": plan_code,
        "keyId": settings.RAZORPAY_KEY_ID,
        "status": rz_status,
        "shortUrl": rz_short_url,
    }


async def verify_subscription(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    razorpay_payment_id: str,
    razorpay_subscription_id: str,
    razorpay_signature: str,
) -> dict[str, Any]:
    """Verify Razorpay subscription payment signature and confirm activation.

    Deliberately thin — only verifies signature and sets status ACTIVE.
    Period dates, license creation and payment record are handled by
    the subscription.activated webhook which arrives seconds later.
    """
    _check_credentials()

    # ── 1. Verify HMAC signature ─────────────────────────────────────────────
    is_valid = _verify_subscription_signature(
        razorpay_payment_id=razorpay_payment_id,
        razorpay_subscription_id=razorpay_subscription_id,
        razorpay_signature=razorpay_signature,
    )
    if not is_valid:
        _logger.warning(
            "Subscription signature verification FAILED for rz_sub_id: %s",
            razorpay_subscription_id,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Payment signature verification failed. The payment may not be genuine.",
        )

    # ── 2. Find subscription in DB ───────────────────────────────────────────
    result = await db.execute(
        select(Subscription)
        .where(
            Subscription.razorpay_subscription_id == razorpay_subscription_id,
            Subscription.user_id == user_id,
        )
        .options(selectinload(Subscription.plan))
    )
    subscription = result.scalar_one_or_none()
    if subscription is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Subscription not found for this user.",
        )

    # ── 3. Mark active — webhook handles period dates, license, payment record
    subscription.status = SubscriptionStatus.ACTIVE
    subscription.updated_date = datetime.now(timezone.utc)
    await _sync_subscription_license(
        db,
        subscription=subscription,
        user_id=user_id,
    )

    await db.commit()

    _logger.info(
        "Subscription verified: rz_sub_id=%s user=%s",
        razorpay_subscription_id,
        user_id,
    )

    return {
        "verified": True,
        "message": "Payment verified. Your subscription is now active!",
        "plan": subscription.plan.code if subscription.plan else "pro",
        "subscriptionId": str(subscription.id),
    }



async def cancel_subscription(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    cancel_at_cycle_end: bool = True,
) -> dict[str, Any]:
    """Cancel a user's Razorpay subscription.

    Flow:
        1. Find the user's active subscription with razorpay_subscription_id
        2. Call Razorpay API to cancel
        3. Update DB status
    """
    _check_credentials()

    # ── 1. Find active subscription ──────────────────────────────────────────
    result = await db.execute(
        select(Subscription).where(
            Subscription.user_id == user_id,
            Subscription.status.in_([
                SubscriptionStatus.ACTIVE,
                SubscriptionStatus.PAST_DUE,
            ]),
            # Paid = billed by a gateway. The free-plan row has neither id.
            or_(
                Subscription.razorpay_subscription_id.isnot(None),
                Subscription.paypal_subscription_id.isnot(None),
            ),
        )
    )
    subscription = result.scalar_one_or_none()

    if subscription is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active subscription found to cancel.",
        )

    # Billed through PayPal: cancel there. Everything below is Razorpay's API.
    if subscription.paypal_subscription_id:
        from app.services.paypal_subscription_service import cancel_paypal_subscription

        return await cancel_paypal_subscription(
            db,
            subscription=subscription,
            user_id=user_id,
            cancel_at_cycle_end=cancel_at_cycle_end,
        )

    rz_subscription_id = subscription.razorpay_subscription_id

    # ── 1a. Which flag can Razorpay actually honour? ─────────────────────────
    # cancel_at_cycle_end=1 asks Razorpay to stop billing at the end of the
    # current cycle. A subscription created with a future start_at has no cycle
    # underway — it sits in `authenticated`, mandate registered, first charge
    # still ahead — so there is no cycle end to schedule against and Razorpay
    # refuses the whole request:
    #
    #     Subscription cannot be cancelled since no billing cycle is going on
    #
    # That is exactly the USD intro-price flow, where the customer paid an
    # upfront addon and the first full charge is a month out. So the window in
    # which someone is most likely to cancel — before the real price ever hits
    # their card — was the one window where cancelling failed outright.
    #
    # The gateway flag and our access policy are separate decisions, and this is
    # where they part company. Razorpay is told to cancel immediately, because
    # killing the mandate now is the entire point and there is no cycle to run
    # out. The customer's access is untouched: they paid for the period ending
    # at start_at and keep it, which the DB update in step 3 preserves.
    gateway_cycle_running = (
        subscription.start_at is None
        or _as_utc(subscription.start_at) <= datetime.now(timezone.utc)
    )
    gateway_cancel_at_cycle_end = cancel_at_cycle_end and gateway_cycle_running

    # ── 1b. Already scheduled? ───────────────────────────────────────────────
    # A cycle-end cancellation leaves the row ACTIVE for up to a month, so a
    # retried request, a double-click, or a second browser tab can land here
    # with the work already done. Calling Razorpay again would be a second
    # cancel on an already-cancelled subscription -- a 400 from them, surfaced
    # to a customer whose cancellation actually succeeded. Report the existing
    # state instead.
    #
    # Only the matching request short-circuits: cancel_at_cycle_end=False on an
    # already-scheduled subscription is a real escalation from "cancel later"
    # to "cancel now", and must still reach Razorpay.
    if subscription.cancel_at_period_end and cancel_at_cycle_end:
        return {
            "cancelled": True,
            "message": (
                "Subscription is already scheduled to cancel at the end of the "
                "current billing period."
            ),
            "accessUntil": subscription.current_period_end,
        }

    # ── 2. Call Razorpay cancel API ──────────────────────────────────────────
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                f"{settings.RAZORPAY_BASE_URL}/subscriptions/{rz_subscription_id}/cancel",
                json={"cancel_at_cycle_end": 1 if gateway_cancel_at_cycle_end else 0},
                auth=(settings.RAZORPAY_KEY_ID, settings.RAZORPAY_KEY_SECRET),
            )

        if response.status_code >= 400:
            error_detail = (
                response.json().get("error", {}).get("description", "Cancel failed")
            )
            _logger.warning(
                "Razorpay subscription cancel failed: %s (rz_sub_id=%s)",
                error_detail,
                rz_subscription_id,
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Razorpay cancel failed: {error_detail}",
            )

    except HTTPException:
        raise
    except Exception as exc:
        _logger.exception(
            "Razorpay subscription cancel error: %s (rz_sub_id=%s)",
            exc,
            rz_subscription_id,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Payment gateway error. Please try again later.",
        )

    # ── 3. Update DB ─────────────────────────────────────────────────────────
    now = datetime.now(timezone.utc)
    access_until = subscription.current_period_end if cancel_at_cycle_end else now

    if not cancel_at_cycle_end:
        subscription.status = SubscriptionStatus.CANCELED
        subscription.current_period_end = now
    # If cancel_at_cycle_end=True, keep status as ACTIVE until webhook confirms

    # Set on both paths. On the immediate path the status already tells the
    # story, but leaving the flag false there would make it mean "cancelled at
    # cycle end" rather than "cancelled", and any later query for cancelled
    # subscriptions would have to know the difference.
    subscription.cancel_at_period_end = True

    subscription.updated_date = now

    await db.commit()

    _logger.info(
        "Subscription cancelled: rz_sub_id=%s user=%s cancel_at_cycle_end=%s",
        rz_subscription_id,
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
