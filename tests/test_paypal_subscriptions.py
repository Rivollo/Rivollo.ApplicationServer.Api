"""PayPal checkout for customers outside India (USD_GATEWAY=paypal).

Nothing here reaches PayPal or a database: the PayPal client is patched and
the session is a mock, as everywhere else in this suite.
"""

import inspect
import json
import sys
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from app.core.config import settings
from app.integrations.paypal import client as paypal
from app.models.subscription_enums import SubscriptionStatus
from app.services import paypal_subscription_service as service
from app.services import paypal_webhook_service as webhooks
from app.services.subscription_deactivation_service import (
    EXPIRY_CANCEL,
    EXPIRY_EXTEND,
    EXPIRY_WAIT,
    decide_expiry,
    normalise_paypal_subscription,
)

NOW = datetime.now(timezone.utc)


def _iso(delta):
    return (NOW + delta).strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture
def paypal_on(monkeypatch):
    monkeypatch.setattr(settings, "USD_GATEWAY", "paypal")
    monkeypatch.setattr(settings, "PAYPAL_BASE_URL", "https://api-m.sandbox.paypal.com")
    monkeypatch.setattr(settings, "PAYPAL_CLIENT_ID", "id")
    monkeypatch.setattr(settings, "PAYPAL_CLIENT_SECRET", "secret")
    monkeypatch.setattr(settings, "PAYPAL_WEBHOOK_ID", "WH-1")


def _subscription(**overrides):
    values = dict(
        id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        paypal_subscription_id="I-ABC",
        status=SubscriptionStatus.PENDING,
        current_period_start=None,
        current_period_end=None,
        cancel_at_period_end=False,
        plan=SimpleNamespace(code="pro", plan_features=[]),
        updated_date=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


# ── gateway switch ───────────────────────────────────────────────────────────


def test_gateway_defaults_to_razorpay(monkeypatch):
    monkeypatch.setattr(settings, "USD_GATEWAY", "razorpay")
    assert settings.usd_gateway() == "razorpay"
    monkeypatch.setattr(settings, "USD_GATEWAY", " PayPal ")
    assert settings.usd_gateway() == "paypal"
    monkeypatch.setattr(settings, "USD_GATEWAY", "something-else")
    assert settings.usd_gateway() == "razorpay"


async def test_paypal_checkout_is_closed_unless_switched_on(monkeypatch):
    monkeypatch.setattr(settings, "USD_GATEWAY", "razorpay")
    with pytest.raises(HTTPException) as exc:
        await service.create_paypal_subscription(
            MagicMock(), user_id=uuid.uuid4(), plan_code="pro", billing_interval="monthly"
        )
    assert exc.value.status_code == 404


async def test_razorpay_usd_checkout_is_closed_when_paypal_is_on(paypal_on, monkeypatch):
    from app.services import usd_subscription_service

    monkeypatch.setattr(settings, "RAZORPAY_KEY_ID", "k")
    monkeypatch.setattr(settings, "RAZORPAY_KEY_SECRET", "s")
    with pytest.raises(HTTPException) as exc:
        await usd_subscription_service.create_usd_subscription(
            MagicMock(), user_id=uuid.uuid4(), plan_code="pro", billing_interval="monthly"
        )
    assert exc.value.status_code == 400
    assert "PayPal" in exc.value.detail


def test_create_checks_everything_before_calling_paypal():
    source = inspect.getsource(service.create_paypal_subscription)
    call = source.index("paypal.create_subscription(")
    for check in (
        "get_blocking_subscription(db",
        "is_india(checkout_country)",
        "_assert_currency_not_locked_to_inr(",
        'plan_id_field="paypal_plan_id"',
    ):
        assert source.index(check) < call
    # a recycled row must not keep a Razorpay id
    assert "_point_at_paypal(" in source


def test_a_recycled_row_is_fully_reset():
    sub = SimpleNamespace(razorpay_subscription_id="sub_old", razorpay_customer_id="cust")
    plan_id = uuid.uuid4()
    service._point_at_paypal(
        sub,
        plan_id=plan_id,
        paypal_subscription_id="I-NEW",
        billing_interval="yearly",
        full_amount=19900,
        billing_country="US",
    )
    assert sub.razorpay_subscription_id is None and sub.razorpay_customer_id is None
    assert sub.paypal_subscription_id == "I-NEW" and sub.plan_id == plan_id
    assert sub.cancel_at_period_end is False and sub.current_period_end is None


# ── verify: PayPal's word, not the browser's ─────────────────────────────────


async def _verify(entity, subscription=None):
    subscription = subscription or _subscription()
    db = MagicMock()
    db.commit = AsyncMock()
    with patch.object(
        service, "get_paypal_subscription", AsyncMock(return_value=subscription)
    ), patch.object(
        paypal, "get_subscription", AsyncMock(return_value=entity)
    ), patch.object(service, "upsert_usd_license", AsyncMock()) as upsert:
        result = await service.verify_paypal_subscription(
            db, user_id=subscription.user_id, paypal_subscription_id="I-ABC"
        )
    return result, subscription, upsert


async def test_verify_activates_an_active_subscription(paypal_on):
    sub = _subscription()
    entity = {
        "status": "ACTIVE",
        "custom_id": str(sub.user_id),
        "billing_info": {"next_billing_time": _iso(timedelta(days=30))},
    }
    result, sub, upsert = await _verify(entity, sub)
    assert result["verified"] is True and result["status"] == "active"
    assert sub.status == SubscriptionStatus.ACTIVE
    assert sub.current_period_end > NOW + timedelta(days=29)
    # replayable endpoint: counters are the webhook's job
    assert upsert.await_args.kwargs["reset_usage"] is False


async def test_verify_waits_while_paypal_is_still_approving(paypal_on):
    sub = _subscription()
    result, sub, upsert = await _verify(
        {"status": "APPROVED", "custom_id": str(sub.user_id)}, sub
    )
    assert result["verified"] is False and result["status"] == "pending"
    assert sub.status == SubscriptionStatus.PENDING
    upsert.assert_not_awaited()


async def test_verify_refuses_another_users_subscription(paypal_on):
    sub = _subscription()
    with pytest.raises(HTTPException) as exc:
        await _verify({"status": "ACTIVE", "custom_id": str(uuid.uuid4())}, sub)
    assert exc.value.status_code == 404
    assert sub.status == SubscriptionStatus.PENDING


async def test_verify_refuses_a_cancelled_subscription(paypal_on):
    sub = _subscription()
    with pytest.raises(HTTPException) as exc:
        await _verify({"status": "CANCELLED", "custom_id": str(sub.user_id)}, sub)
    assert exc.value.status_code == 400


# ── webhooks ─────────────────────────────────────────────────────────────────


def test_subscription_id_comes_from_the_right_field():
    assert webhooks.subscription_id_of("BILLING.SUBSCRIPTION.ACTIVATED", {"id": "I-1"}) == "I-1"
    assert (
        webhooks.subscription_id_of(
            "PAYMENT.SALE.COMPLETED", {"id": "SALE", "billing_agreement_id": "I-2"}
        )
        == "I-2"
    )
    assert webhooks.subscription_id_of("PAYMENT.SALE.COMPLETED", {"id": "SALE"}) is None


def test_sale_amount_is_converted_to_cents():
    assert webhooks.sale_amount_minor({"amount": {"total": "20.00", "currency": "USD"}}) == (
        2000,
        "USD",
    )
    assert webhooks.sale_amount_minor({"amount": {"total": "19.99", "currency": "USD"}})[0] == 1999


def test_verify_body_keeps_the_event_bytes_exactly():
    raw = b'{"id":"WH-9","resource":{"amount":{"total":"20.00"}},  "z":1}'
    headers = {
        "PayPal-Auth-Algo": "SHA256withRSA",
        "PayPal-Cert-Url": "https://api.paypal.com/cert",
        "PayPal-Transmission-Id": "t-1",
        "PayPal-Transmission-Sig": "sig",
        "PayPal-Transmission-Time": "2026-11-27T10:00:00Z",
    }
    body = paypal.build_verify_body(webhook_id="WH-1", headers=headers, raw_event=raw)
    assert raw in body
    parsed = json.loads(body)
    assert parsed["webhook_id"] == "WH-1"
    assert parsed["transmission_id"] == "t-1"
    assert parsed["webhook_event"]["id"] == "WH-9"


def test_verify_body_needs_every_signature_header():
    assert paypal.build_verify_body(webhook_id="WH-1", headers={}, raw_event=b"{}") is None


async def _deliver(payload, *, genuine=True, subscription=None, claim=True):
    db = MagicMock()
    row = object() if claim else None
    with patch.object(
        paypal, "verify_webhook_signature", AsyncMock(return_value=genuine)
    ), patch.object(
        webhooks.webhook_inbox, "claim_event", AsyncMock(return_value=row)
    ) as claim_event, patch.object(
        webhooks.webhook_inbox, "mark_processed", AsyncMock()
    ) as processed, patch.object(
        webhooks.webhook_inbox, "record_failure", AsyncMock()
    ), patch.object(
        webhooks, "get_paypal_subscription", AsyncMock(return_value=subscription)
    ), patch.object(
        webhooks, "grant_from_gateway", AsyncMock()
    ) as grant, patch.object(
        webhooks, "revoke_license", AsyncMock()
    ) as revoke:
        status_code, body = await webhooks.handle_paypal_webhook(
            db, headers={}, payload_bytes=json.dumps(payload).encode()
        )
    return status_code, body, SimpleNamespace(
        claim=claim_event, processed=processed, grant=grant, revoke=revoke
    )


async def test_unsigned_webhook_is_rejected_and_changes_nothing():
    sub = _subscription()
    code, _, calls = await _deliver(
        {"id": "WH-1", "event_type": "BILLING.SUBSCRIPTION.ACTIVATED", "resource": {"id": "I-ABC"}},
        genuine=False,
        subscription=sub,
    )
    assert code == 400
    calls.claim.assert_not_awaited()
    calls.grant.assert_not_awaited()


async def test_activation_grants_and_starts_a_fresh_period():
    sub = _subscription(cancel_at_period_end=True)
    with patch.object(paypal, "get_subscription", AsyncMock(return_value={"status": "ACTIVE"})):
        code, _, calls = await _deliver(
            {
                "id": "WH-1",
                "event_type": "BILLING.SUBSCRIPTION.ACTIVATED",
                "resource": {"id": "I-ABC"},
            },
            subscription=sub,
        )
    assert code == 200
    assert calls.claim.await_args.kwargs["event_id"] == "paypal_WH-1"
    assert calls.grant.await_args.kwargs["reset_usage"] is True
    assert sub.cancel_at_period_end is False
    calls.processed.assert_awaited_once()


async def test_a_duplicate_event_is_not_processed_twice():
    code, _, calls = await _deliver(
        {"id": "WH-1", "event_type": "BILLING.SUBSCRIPTION.ACTIVATED", "resource": {"id": "I-ABC"}},
        subscription=_subscription(),
        claim=False,
    )
    assert code == 200
    calls.grant.assert_not_awaited()


async def test_cancellation_keeps_the_period_that_was_paid_for():
    sub = _subscription(
        status=SubscriptionStatus.ACTIVE, current_period_end=NOW + timedelta(days=10)
    )
    await _deliver(
        {"id": "WH-2", "event_type": "BILLING.SUBSCRIPTION.CANCELLED", "resource": {"id": "I-ABC"}},
        subscription=sub,
    )
    assert sub.status == SubscriptionStatus.ACTIVE
    assert sub.cancel_at_period_end is True


async def test_cancellation_after_the_period_ends_access_now():
    sub = _subscription(
        status=SubscriptionStatus.PAST_DUE, current_period_end=NOW - timedelta(days=1)
    )
    _, _, calls = await _deliver(
        {"id": "WH-3", "event_type": "BILLING.SUBSCRIPTION.SUSPENDED", "resource": {"id": "I-ABC"}},
        subscription=sub,
    )
    assert sub.status == SubscriptionStatus.CANCELED
    calls.revoke.assert_awaited_once()


async def test_failed_payment_marks_past_due():
    sub = _subscription(status=SubscriptionStatus.ACTIVE)
    await _deliver(
        {
            "id": "WH-4",
            "event_type": "BILLING.SUBSCRIPTION.PAYMENT.FAILED",
            "resource": {"id": "I-ABC"},
        },
        subscription=sub,
    )
    assert sub.status == SubscriptionStatus.PAST_DUE


async def test_a_handler_failure_asks_paypal_to_redeliver():
    sub = _subscription(status=SubscriptionStatus.ACTIVE)
    with patch.object(
        paypal, "get_subscription", AsyncMock(side_effect=paypal.PayPalError("down", 503))
    ):
        code, _, calls = await _deliver(
            {
                "id": "WH-5",
                "event_type": "PAYMENT.SALE.COMPLETED",
                "resource": {"id": "SALE-1", "billing_agreement_id": "I-ABC"},
            },
            subscription=sub,
        )
    assert code == 500
    calls.processed.assert_not_awaited()


async def test_unhandled_event_types_are_acknowledged():
    code, body, calls = await _deliver(
        {"id": "WH-6", "event_type": "CUSTOMER.DISPUTE.CREATED", "resource": {}}
    )
    assert code == 200 and body.get("skipped") is True
    calls.claim.assert_not_awaited()


# ── expiry job reads PayPal the same way it reads Razorpay ───────────────────


def _decide(entity):
    return decide_expiry(
        period_end=NOW - timedelta(hours=1),
        has_gateway_subscription=True,
        cancel_at_period_end=False,
        gateway=normalise_paypal_subscription(entity),
        gateway_lookup_failed=False,
        now=NOW,
    )


def test_expiry_job_extends_a_paypal_subscription_that_has_renewed():
    entity = {"status": "ACTIVE", "billing_info": {"next_billing_time": _iso(timedelta(days=30))}}
    assert _decide(entity) == EXPIRY_EXTEND


def test_expiry_job_waits_for_a_paypal_charge_that_is_due():
    entity = {"status": "ACTIVE", "billing_info": {"next_billing_time": _iso(-timedelta(hours=1))}}
    assert _decide(entity) == EXPIRY_WAIT


def test_expiry_job_ends_a_paypal_subscription_that_stopped_billing():
    for status in ("SUSPENDED", "CANCELLED", "EXPIRED"):
        assert _decide({"status": status}) == EXPIRY_CANCEL


# ── "paid" means billed by either gateway ────────────────────────────────────


def test_paid_checks_count_paypal_subscriptions():
    from app.services import billing_currency, razorpay_subscription_service, subscription_guard

    for fn in (
        billing_currency.get_locked_currency,
        subscription_guard.get_blocking_subscription,
        razorpay_subscription_service.cancel_subscription,
    ):
        assert "paypal_subscription_id" in inspect.getsource(fn)
    assert "cancel_paypal_subscription" in inspect.getsource(
        razorpay_subscription_service.cancel_subscription
    )


def test_pricing_reports_the_gateway(monkeypatch):
    from app.schemas.pricing import PricingResponse

    assert "checkout_gateway" in PricingResponse.model_fields
    from app.services import pricing_service

    assert "paypal_plan_id" in inspect.getsource(pricing_service._usd_periods)


# ── late or replayed events never re-grant (review item 1) ───────────────────


_ACTIVATED = {
    "id": "WH-7",
    "event_type": "BILLING.SUBSCRIPTION.ACTIVATED",
    "resource": {"id": "I-ABC"},
}
_SALE = {
    "id": "WH-8",
    "event_type": "PAYMENT.SALE.COMPLETED",
    "resource": {"id": "SALE-9", "billing_agreement_id": "I-ABC"},
}


async def test_late_activation_does_not_revive_a_cancelled_row():
    sub = _subscription(status=SubscriptionStatus.CANCELED, cancel_at_period_end=True)
    with patch.object(paypal, "get_subscription", AsyncMock(return_value={"status": "ACTIVE"})):
        code, _, calls = await _deliver(_ACTIVATED, subscription=sub)
    assert code == 200
    calls.grant.assert_not_awaited()
    assert sub.status == SubscriptionStatus.CANCELED and sub.cancel_at_period_end is True
    calls.processed.assert_awaited_once()


async def test_late_activation_does_not_undo_a_cycle_end_cancel():
    # cancelled at cycle end: still ACTIVE here, already CANCELLED at PayPal
    sub = _subscription(status=SubscriptionStatus.ACTIVE, cancel_at_period_end=True)
    with patch.object(
        paypal, "get_subscription", AsyncMock(return_value={"status": "CANCELLED"})
    ):
        _, _, calls = await _deliver(_ACTIVATED, subscription=sub)
    calls.grant.assert_not_awaited()
    assert sub.cancel_at_period_end is True


async def test_late_sale_records_the_payment_but_does_not_regrant():
    sub = _subscription(status=SubscriptionStatus.CANCELED)
    with patch.object(
        paypal, "get_subscription", AsyncMock(return_value={"status": "CANCELLED"})
    ), patch.object(webhooks, "_save_payment", AsyncMock()) as save:
        code, _, calls = await _deliver(_SALE, subscription=sub)
    assert code == 200
    save.assert_awaited_once()
    calls.grant.assert_not_awaited()


async def test_sale_on_an_active_subscription_grants():
    sub = _subscription(status=SubscriptionStatus.ACTIVE)
    with patch.object(
        paypal, "get_subscription", AsyncMock(return_value={"status": "ACTIVE"})
    ), patch.object(webhooks, "_save_payment", AsyncMock()):
        _, _, calls = await _deliver(_SALE, subscription=sub)
    assert calls.grant.await_args.kwargs["reset_usage"] is True


async def test_verify_never_regrants_a_cancelled_row(paypal_on):
    sub = _subscription(status=SubscriptionStatus.CANCELED)
    with pytest.raises(HTTPException) as exc:
        await _verify({"status": "ACTIVE", "custom_id": str(sub.user_id)}, sub)
    assert exc.value.status_code == 400
    assert sub.status == SubscriptionStatus.CANCELED


# ── a PayPal subscription with no row: adopt or cancel (items 2 and 3) ───────


def _db_returning(*scalars):
    """A session whose execute() returns these rows, one per call."""
    db = MagicMock()
    results = []
    for value in scalars:
        result = MagicMock()
        result.scalars.return_value.first.return_value = value
        results.append(result)
    db.execute = AsyncMock(side_effect=results)
    db.flush = AsyncMock()
    db.commit = AsyncMock()
    return db


def _entity(user_id, status="ACTIVE", plan_id="P-YEARLY"):
    return {"id": "I-OLD", "status": status, "custom_id": str(user_id), "plan_id": plan_id}


async def test_orphan_is_adopted_with_the_plan_paypal_is_charging():
    user_id = uuid.uuid4()
    pending = _subscription(user_id=user_id, paypal_subscription_id="I-NEW", plan_id=None)
    price = SimpleNamespace(plan_id=uuid.uuid4(), billing_interval="yearly", price_inr=199)
    db = _db_returning(price, pending)
    adopted = _subscription(paypal_subscription_id="I-OLD")
    with patch(
        "app.services.subscription_guard.get_blocking_subscription", AsyncMock(return_value=None)
    ), patch.object(
        service, "get_paypal_subscription", AsyncMock(return_value=adopted)
    ), patch.object(paypal, "cancel_subscription", AsyncMock()) as cancel:
        row, outcome = await service.adopt_paypal_subscription(db, _entity(user_id))
    assert outcome == service.ADOPTED and row is adopted
    assert pending.paypal_subscription_id == "I-OLD"
    assert pending.plan_id == price.plan_id and pending.billing_interval == "yearly"
    assert pending.full_amount == 19900
    cancel.assert_not_awaited()


async def test_duplicate_of_a_paid_subscription_is_cancelled_at_paypal():
    user_id = uuid.uuid4()
    blocking = _subscription(
        user_id=user_id, paypal_subscription_id="I-PAID", status=SubscriptionStatus.ACTIVE
    )
    db = _db_returning()
    with patch(
        "app.services.subscription_guard.get_blocking_subscription",
        AsyncMock(return_value=blocking),
    ), patch.object(paypal, "cancel_subscription", AsyncMock()) as cancel:
        row, outcome = await service.adopt_paypal_subscription(db, _entity(user_id))
    assert row is None and outcome == service.DUPLICATE
    assert cancel.await_args.args[0] == "I-OLD"
    db.flush.assert_not_awaited()


async def test_duplicate_awaiting_approval_is_left_for_its_activation():
    user_id = uuid.uuid4()
    blocking = _subscription(user_id=user_id, paypal_subscription_id="I-PAID")
    with patch(
        "app.services.subscription_guard.get_blocking_subscription",
        AsyncMock(return_value=blocking),
    ), patch.object(paypal, "cancel_subscription", AsyncMock()) as cancel:
        _, outcome = await service.adopt_paypal_subscription(
            _db_returning(), _entity(user_id, status="APPROVED")
        )
    assert outcome == service.DUPLICATE
    cancel.assert_not_awaited()


async def test_orphan_without_a_user_or_already_over_is_not_adopted():
    for entity in (
        {"id": "I-X", "status": "ACTIVE", "custom_id": "not-a-uuid"},
        _entity(uuid.uuid4(), status="CANCELLED"),
    ):
        row, outcome = await service.adopt_paypal_subscription(_db_returning(), entity)
        assert row is None and outcome == service.NOT_ADOPTABLE


async def test_orphan_on_an_unknown_paypal_plan_is_not_adopted():
    with patch(
        "app.services.subscription_guard.get_blocking_subscription", AsyncMock(return_value=None)
    ):
        row, outcome = await service.adopt_paypal_subscription(
            _db_returning(None), _entity(uuid.uuid4())
        )
    assert row is None and outcome == service.NOT_ADOPTABLE


async def test_webhook_for_an_orphan_adopts_then_grants():
    adopted = _subscription(paypal_subscription_id="I-ABC")
    with patch.object(
        paypal, "get_subscription", AsyncMock(return_value={"status": "ACTIVE"})
    ), patch.object(
        webhooks, "adopt_paypal_subscription", AsyncMock(return_value=(adopted, "adopted"))
    ) as adopt:
        code, _, calls = await _deliver(_ACTIVATED, subscription=None)
    assert code == 200
    adopt.assert_awaited_once()
    calls.grant.assert_awaited_once()


async def test_webhook_for_a_duplicate_grants_nothing():
    with patch.object(
        paypal, "get_subscription", AsyncMock(return_value={"status": "ACTIVE"})
    ), patch.object(
        webhooks, "adopt_paypal_subscription", AsyncMock(return_value=(None, "duplicate"))
    ):
        code, _, calls = await _deliver(_ACTIVATED, subscription=None)
    assert code == 200
    calls.grant.assert_not_awaited()
    calls.processed.assert_awaited_once()


async def test_webhook_retries_when_the_duplicate_cancel_fails():
    with patch.object(
        paypal, "get_subscription", AsyncMock(return_value={"status": "ACTIVE"})
    ), patch.object(
        webhooks,
        "adopt_paypal_subscription",
        AsyncMock(side_effect=paypal.PayPalError("down", 503)),
    ):
        code, _, calls = await _deliver(_ACTIVATED, subscription=None)
    assert code == 500
    calls.processed.assert_not_awaited()


async def _verify_orphan(entity, adopt_result):
    db = MagicMock()
    db.commit = AsyncMock()
    with patch.object(
        service, "get_paypal_subscription", AsyncMock(return_value=None)
    ), patch.object(
        paypal, "get_subscription", AsyncMock(return_value=entity)
    ), patch.object(
        service, "adopt_paypal_subscription", AsyncMock(return_value=adopt_result)
    ), patch.object(service, "upsert_usd_license", AsyncMock()):
        return await service.verify_paypal_subscription(
            db, user_id=uuid.UUID(entity["custom_id"]), paypal_subscription_id="I-OLD"
        ), db


async def test_verify_adopts_the_attempt_the_customer_approved(paypal_on):
    user_id = uuid.uuid4()
    adopted = _subscription(user_id=user_id, paypal_subscription_id="I-OLD")
    result, db = await _verify_orphan(_entity(user_id), (adopted, service.ADOPTED))
    assert result["verified"] is True
    assert adopted.status == SubscriptionStatus.ACTIVE


async def test_verify_reports_a_cancelled_duplicate(paypal_on):
    user_id = uuid.uuid4()
    with pytest.raises(HTTPException) as exc:
        await _verify_orphan(_entity(user_id), (None, service.DUPLICATE))
    assert exc.value.status_code == 409
    assert exc.value.detail == service.DUPLICATE_DETAIL


# ── promo is PayPal-aware (items 4 and 5) ────────────────────────────────────


def test_returning_customer_check_counts_paypal():
    from app.services import usd_promo_service

    assert "paypal_subscription_id" in inspect.getsource(
        usd_promo_service.has_prior_paid_subscription
    )


async def test_pricing_does_not_advertise_the_promo_under_paypal(paypal_on, monkeypatch):
    from app.services import pricing_service

    monkeypatch.setattr(pricing_service, "resolve_display_country", lambda r: "US")
    monkeypatch.setattr(pricing_service, "_locked_currency", AsyncMock(return_value=None))
    tiers = AsyncMock(return_value=[])
    monkeypatch.setattr(pricing_service, "_cached_tiers", tiers)
    response = await pricing_service.get_pricing(MagicMock(), request=MagicMock())
    assert tiers.await_args.kwargs["show_promo"] is False
    assert response.checkout_gateway == "paypal"

    monkeypatch.setattr(settings, "USD_GATEWAY", "razorpay")
    await pricing_service.get_pricing(MagicMock(), request=MagicMock())
    assert tiers.await_args.kwargs["show_promo"] is True


def test_paypal_is_off_without_an_explicit_base_url(monkeypatch):
    # an unset variable must never mean "live PayPal"
    monkeypatch.setattr(settings, "PAYPAL_CLIENT_ID", "id")
    monkeypatch.setattr(settings, "PAYPAL_CLIENT_SECRET", "secret")
    monkeypatch.setattr(settings, "PAYPAL_BASE_URL", "")
    assert paypal.is_configured() is False
    monkeypatch.setattr(settings, "PAYPAL_BASE_URL", "https://api-m.sandbox.paypal.com")
    assert paypal.is_configured() is True


# ── scripts/paypal_setup.py ──────────────────────────────────────────────────


def _setup_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "paypal_setup.py"
    spec = importlib.util.spec_from_file_location("paypal_setup", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def test_setup_subscribes_the_webhook_to_every_handled_event():
    assert set(_setup_script().WEBHOOK_EVENTS) == set(webhooks._EVENT_HANDLERS)


def test_setup_builds_a_usd_plan_that_bills_until_cancelled():
    setup = _setup_script()
    body = setup.plan_body("PROD-1", setup.parse_plan("pro:yearly:290"))
    cycle = body["billing_cycles"][0]
    assert cycle["frequency"] == {"interval_unit": "YEAR", "interval_count": 1}
    assert cycle["total_cycles"] == 0
    assert cycle["pricing_scheme"]["fixed_price"] == {"value": "290.00", "currency_code": "USD"}
    assert body["status"] == "ACTIVE" and body["product_id"] == "PROD-1"


def test_setup_sql_only_links_a_row_with_the_same_price():
    setup = _setup_script()
    sql = setup.update_sql(setup.parse_plan("Pro:Monthly:29"), "P-123")
    assert "paypal_plan_id = 'P-123'" in sql
    assert "p.code = 'pro'" in sql and "billing_interval = 'monthly'" in sql
    assert "pp.currency = 'USD'" in sql and "pp.price_inr = 29" in sql


@pytest.mark.parametrize("bad", ["pro:weekly:29", "pro:monthly:0", "pro:monthly", "pro:monthly:9.5"])
def test_setup_rejects_a_malformed_plan(bad):
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        _setup_script().parse_plan(bad)
