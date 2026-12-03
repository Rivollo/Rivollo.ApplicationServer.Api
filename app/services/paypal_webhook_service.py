"""PayPal subscription webhooks.

    BILLING.SUBSCRIPTION.ACTIVATED        approved and running -> grant
    PAYMENT.SALE.COMPLETED                a charge succeeded (first or renewal)
                                          -> new period, counters restart
    BILLING.SUBSCRIPTION.PAYMENT.FAILED   a charge failed; PayPal retries
                                          -> past_due
    BILLING.SUBSCRIPTION.CANCELLED        billing stopped (customer or us)
    BILLING.SUBSCRIPTION.SUSPENDED        billing stopped after failed retries
    BILLING.SUBSCRIPTION.EXPIRED          the plan's cycles ran out
        -> the paid period is honoured, then the plan ends

A grant is never taken on the event's word alone. Events arrive late and are
redelivered for days, so an ACTIVATED or SALE.COMPLETED can land after the
customer cancelled. Before granting, the handler re-reads the subscription from
PayPal and requires it to be ACTIVE there, and never touches a row we have
already ended (CANCELED).

An event for a PayPal subscription we hold no row for is adopted or, if it
duplicates one the user already pays for, cancelled at PayPal
(paypal_subscription_service.adopt_paypal_subscription).

Every event is verified with PayPal (verify-webhook-signature) before it is
believed, recorded in the webhook inbox under PayPal's event id, and processed
at most once.

Unlike the Razorpay handler this one answers non-2xx when processing fails:
PayPal redelivers a failed event for up to three days and does not disable the
webhook, so a retry is the right outcome for a transient error.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Awaitable, Callable, Mapping, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.geo import USD
from app.integrations.paypal import client as paypal
from app.integrations.paypal.client import PayPalError
from app.models.payment import Payment, PaymentStatus
from app.models.subscription import Subscription
from app.models.subscription_enums import SubscriptionStatus
from app.services import webhook_inbox
from app.services.paypal_subscription_service import (
    PP_ACTIVE,
    adopt_paypal_subscription,
    get_paypal_subscription,
    grant_from_gateway,
    revoke_license,
)

_logger = logging.getLogger("rivollo.paypal_webhook_service")

Handler = Callable[[AsyncSession, Subscription, dict], Awaitable[None]]


def subscription_id_of(event_type: str, resource: dict) -> Optional[str]:
    """The PayPal subscription an event is about. A subscription event carries
    the subscription itself; a sale carries it as billing_agreement_id."""
    if event_type.startswith("BILLING.SUBSCRIPTION."):
        value = resource.get("id")
    else:
        value = resource.get("billing_agreement_id")
    return value if isinstance(value, str) and value else None


def sale_amount_minor(resource: dict) -> tuple[int, str]:
    """A sale's amount in minor units, and its currency."""
    amount = resource.get("amount") or {}
    currency = amount.get("currency") or amount.get("currency_code") or USD
    try:
        total = Decimal(str(amount.get("total") or amount.get("value") or "0"))
    except InvalidOperation:
        total = Decimal(0)
    return int((total * 100).to_integral_value()), currency


def _period_has_time_left(subscription: Subscription, now: datetime) -> bool:
    end = subscription.current_period_end
    if end is None:
        return False
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    return end > now


async def _save_payment(db: AsyncSession, subscription: Subscription, resource: dict) -> None:
    """Record a charge. Idempotent on PayPal's sale id. The gateway columns
    are named for Razorpay; the ``paypal_`` key keeps the two apart."""
    sale_id = resource.get("id")
    if not sale_id:
        return
    order_key = f"paypal_{subscription.paypal_subscription_id}_{sale_id}"
    existing = await db.execute(select(Payment).where(Payment.razorpay_order_id == order_key))
    if existing.scalar_one_or_none() is not None:
        return
    amount, currency = sale_amount_minor(resource)
    db.add(
        Payment(
            user_id=subscription.user_id,
            subscription_id=subscription.id,
            razorpay_order_id=order_key,
            razorpay_payment_id=sale_id,
            razorpay_signature="paypal_webhook",
            amount=amount,
            currency=currency,
            plan_code=subscription.plan.code if subscription.plan else "unknown",
            status=PaymentStatus.CAPTURED,
        )
    )
    await db.flush()


# ─────────────────────────────────────────────────────────────────────────────
# Event handlers
# ─────────────────────────────────────────────────────────────────────────────


async def _current_entity(subscription: Subscription) -> dict:
    """The subscription as PayPal has it now — not as the event describes it,
    which may be days old. Raises PayPalError (-> redelivery) on failure."""
    entity = await paypal.get_subscription(subscription.paypal_subscription_id)
    if entity is None:
        raise PayPalError("PayPal no longer has the subscription this event is about.")
    return entity


def _may_grant(subscription: Subscription, entity: dict, event: str) -> bool:
    """Grant only a row we have not ended, for a subscription PayPal still
    reports as ACTIVE. Anything else is a late or replayed event."""
    if subscription.status == SubscriptionStatus.CANCELED:
        _logger.info(
            "PayPal %s for pp_sub_id=%s ignored: already cancelled here.",
            event,
            subscription.paypal_subscription_id,
        )
        return False
    if entity.get("status") != PP_ACTIVE:
        _logger.info(
            "PayPal %s for pp_sub_id=%s ignored: PayPal now reports %s.",
            event,
            subscription.paypal_subscription_id,
            entity.get("status"),
        )
        return False
    return True


async def _handle_activated(db: AsyncSession, subscription: Subscription, resource: dict) -> None:
    entity = await _current_entity(subscription)
    if not _may_grant(subscription, entity, "ACTIVATED"):
        return
    # PayPal says it is running and will bill again, so nothing is scheduled
    # to end.
    subscription.cancel_at_period_end = False
    await grant_from_gateway(db, subscription, entity, reset_usage=True)


async def _handle_sale_completed(
    db: AsyncSession, subscription: Subscription, resource: dict
) -> None:
    """A charge succeeded. The sale does not say when the next one is due, so
    the period is read from the subscription at PayPal.

    The payment is recorded whatever happens next — the money was taken."""
    entity = await _current_entity(subscription)
    await _save_payment(db, subscription, resource)
    if not _may_grant(subscription, entity, "SALE.COMPLETED"):
        return
    await grant_from_gateway(db, subscription, entity, reset_usage=True)


async def _handle_payment_failed(
    db: AsyncSession, subscription: Subscription, resource: dict
) -> None:
    if subscription.status == SubscriptionStatus.ACTIVE:
        subscription.status = SubscriptionStatus.PAST_DUE
        subscription.updated_date = datetime.now(timezone.utc)


async def _handle_billing_stopped(
    db: AsyncSession, subscription: Subscription, resource: dict
) -> None:
    """Cancelled, suspended or expired: no further charge will come.

    What was paid for is kept. While the period has time left the subscription
    stays as it is, flagged cancel_at_period_end, and the expiry job ends it on
    that date. Otherwise it ends now.
    """
    now = datetime.now(timezone.utc)
    subscription.updated_date = now
    if subscription.status == SubscriptionStatus.ACTIVE and _period_has_time_left(
        subscription, now
    ):
        subscription.cancel_at_period_end = True
        return
    subscription.status = SubscriptionStatus.CANCELED
    subscription.cancel_at_period_end = True
    await revoke_license(db, subscription)


_EVENT_HANDLERS: dict[str, Handler] = {
    "BILLING.SUBSCRIPTION.ACTIVATED": _handle_activated,
    "PAYMENT.SALE.COMPLETED": _handle_sale_completed,
    "BILLING.SUBSCRIPTION.PAYMENT.FAILED": _handle_payment_failed,
    "BILLING.SUBSCRIPTION.CANCELLED": _handle_billing_stopped,
    "BILLING.SUBSCRIPTION.SUSPENDED": _handle_billing_stopped,
    "BILLING.SUBSCRIPTION.EXPIRED": _handle_billing_stopped,
}


async def _adopt(
    db: AsyncSession, event_type: str, paypal_subscription_id: str
) -> Optional[Subscription]:
    """No row points to this PayPal subscription: adopt it for its user, or
    cancel it at PayPal as a duplicate. None when there is nothing to process."""
    entity = await paypal.get_subscription(paypal_subscription_id)
    if entity is None:
        _logger.warning(
            "PayPal webhook %s: pp_sub_id=%s unknown here and at PayPal",
            event_type,
            paypal_subscription_id,
        )
        return None
    subscription, outcome = await adopt_paypal_subscription(db, entity)
    if subscription is None:
        _logger.warning(
            "PayPal webhook %s: pp_sub_id=%s not processed (%s)",
            event_type,
            paypal_subscription_id,
            outcome,
        )
    return subscription


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────


async def handle_paypal_webhook(
    db: AsyncSession, *, headers: Mapping[str, str], payload_bytes: bytes
) -> tuple[int, dict[str, Any]]:
    """Process one webhook delivery. Returns ``(http_status, body)``.

    200  handled, skipped, or a duplicate
    400  not from PayPal (signature), or not an event
    500  a transient failure — PayPal will redeliver
    """
    try:
        genuine = await paypal.verify_webhook_signature(
            headers=headers, raw_event=payload_bytes
        )
    except PayPalError as exc:
        _logger.error("PayPal webhook verification could not be completed: %s", exc.detail)
        return 500, {"status": "retry"}
    if not genuine:
        _logger.warning("PayPal webhook signature verification FAILED.")
        return 400, {"status": "rejected"}

    try:
        payload = json.loads(payload_bytes)
    except ValueError:
        return 400, {"status": "rejected"}
    if not isinstance(payload, dict):
        return 400, {"status": "rejected"}

    event_type = str(payload.get("event_type") or "")
    event_id = str(payload.get("id") or "")
    resource = payload.get("resource") if isinstance(payload.get("resource"), dict) else {}
    _logger.info("PayPal webhook received: event=%s id=%s", event_type, event_id)

    handler = _EVENT_HANDLERS.get(event_type)
    if handler is None:
        return 200, {"status": "ok", "skipped": True}

    paypal_subscription_id = subscription_id_of(event_type, resource)
    if not paypal_subscription_id or not event_id:
        # e.g. a one-off sale that is not a subscription payment
        return 200, {"status": "ok", "skipped": True}

    event_row = await webhook_inbox.claim_event(
        db,
        event_id=f"paypal_{event_id}",
        event=event_type,
        rz_subscription_id=paypal_subscription_id,
        payload=payload,
    )
    if event_row is None:
        return 200, {"status": "ok"}

    try:
        subscription = await get_paypal_subscription(db, paypal_subscription_id)
        if subscription is None:
            subscription = await _adopt(db, event_type, paypal_subscription_id)
        if subscription is not None:
            await handler(db, subscription, resource)
        await webhook_inbox.mark_processed(db, event_row)
    except Exception as exc:
        _logger.exception(
            "PayPal webhook handler failed for event=%s pp_sub_id=%s: %s",
            event_type,
            paypal_subscription_id,
            exc,
        )
        await webhook_inbox.record_failure(
            db, event_id=f"paypal_{event_id}", error=str(exc)
        )
        return 500, {"status": "retry"}

    return 200, {"status": "ok"}
