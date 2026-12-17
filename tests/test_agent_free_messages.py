"""Free AI Assistant messages for free-plan sellers (AGENT_FREE_MESSAGES).

A free-plan seller gets AGENT_FREE_MESSAGES messages at no charge, once per
account. A free message is recorded with multiplier 0, skips the credit check,
is charged 0 on settle, and still records its cost. A failed one does not use
up the allowance. Nothing else about billing changes.

The repository and the plan lookup are patched: nothing connects to a database.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy.dialects import postgresql

from app.api.deps import get_current_user, get_db
from app.core.config import settings
from app.database.agent_billing_repo import agent_billing_repository
from app.main import app
from app.models.agent_billing import AgentUsage
from app.services.agent_billing import hold_service as hold_module
from app.services.agent_billing import settle_service as settle_module
from app.services.agent_billing.hold_service import (
    FREE_MULTIPLIER,
    NO_CREDITS_DETAIL,
    PROMPT_MAX_CHARS,
    AgentHoldService,
    clean_prompt,
    free_messages_used_detail,
    is_free_message,
)
from app.services.agent_billing.pricing_service import LlmCallUsage, MessageCost
from app.services.agent_billing.settle_service import AgentSettleService

USER = uuid.uuid4()
NOW = datetime.now(timezone.utc)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def billing_settings(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_AGENT_BILLING", True)
    monkeypatch.setattr(settings, "AGENT_FREE_MESSAGES", 5)
    monkeypatch.setattr(settings, "AGENT_BILLING_MULTIPLIER", 2.0)
    monkeypatch.setattr(settings, "AGENT_CREDIT_USD_VALUE", 0.01)
    monkeypatch.setattr(settings, "AGENT_MIN_CREDITS", 1)
    monkeypatch.setattr(settings, "AGENT_HOLD_CHUNK_CREDITS", 3)
    monkeypatch.setattr(settings, "AGENT_MAX_CREDITS_PER_MESSAGE", 30)
    monkeypatch.setattr(settings, "AGENT_HOLD_TTL_MINUTES", 30)


def _license(limit=0, used=0):
    return SimpleNamespace(limit_max_ai_credits=limit, usage_ai_credits=used)


class Billing:
    """Patches the repository and the plan lookup the services use."""

    def __init__(self, monkeypatch, *, plan="free", used_messages=0, license_obj=None,
                 open_holds=0):
        self.plan = plan
        self.used_messages = used_messages
        self.license = license_obj if license_obj is not None else _license()
        self.added: list[AgentUsage] = []

        monkeypatch.setattr(
            agent_billing_repository, "lock_active_license",
            AsyncMock(side_effect=lambda db, uid: self.license),
        )
        monkeypatch.setattr(
            agent_billing_repository, "count_used_messages",
            AsyncMock(side_effect=lambda db, uid, now: self.used_messages),
        )
        monkeypatch.setattr(
            agent_billing_repository, "sum_open_holds", AsyncMock(return_value=open_holds)
        )
        monkeypatch.setattr(agent_billing_repository, "add_usage", self._add)
        monkeypatch.setattr(
            hold_module.LicensingService, "get_user_plan_code",
            AsyncMock(side_effect=lambda db, uid: self.plan),
        )

    def _add(self, db, usage):
        self.added.append(usage)


def _db():
    db = MagicMock()
    db.commit = AsyncMock()
    db.rollback = AsyncMock()
    return db


# --------------------------------------------------------------------------- #
# Opening a message
# --------------------------------------------------------------------------- #
async def test_free_plan_first_message_is_free(monkeypatch):
    b = Billing(monkeypatch, plan="free", used_messages=0)
    hold = await AgentHoldService.open_hold(_db(), USER)

    usage = b.added[0]
    assert usage.multiplier == FREE_MULTIPLIER
    assert is_free_message(usage)
    assert hold.free_message is True
    assert hold.free_messages_remaining == 4
    assert hold.available_credits is None


async def test_free_plan_fifth_message_is_the_last_free_one(monkeypatch):
    Billing(monkeypatch, plan="free", used_messages=4)
    hold = await AgentHoldService.open_hold(_db(), USER)
    assert hold.free_message is True
    assert hold.free_messages_remaining == 0


async def test_free_plan_sixth_message_is_refused_with_upgrade_message(monkeypatch):
    b = Billing(monkeypatch, plan="free", used_messages=5, license_obj=_license(limit=0))
    db = _db()
    with pytest.raises(HTTPException) as exc:
        await AgentHoldService.open_hold(db, USER)

    assert exc.value.status_code == 400
    assert exc.value.detail == free_messages_used_detail(5)
    assert "Upgrade your plan" in exc.value.detail
    assert b.added == []
    db.rollback.assert_awaited()


async def test_free_plan_with_leftover_credits_pays_after_free_messages(monkeypatch):
    """A free-plan seller who still has credits (e.g. left from an old plan)
    uses them once the free messages are gone, at the normal rate."""
    b = Billing(monkeypatch, plan="free", used_messages=5, license_obj=_license(limit=100, used=10))
    hold = await AgentHoldService.open_hold(_db(), USER)

    usage = b.added[0]
    assert not is_free_message(usage)
    assert usage.multiplier == Decimal("2.0")
    assert hold.free_message is False
    assert hold.free_messages_remaining == 0
    assert hold.available_credits == 100 - 10 - 3


async def test_paid_plan_is_unchanged(monkeypatch):
    b = Billing(monkeypatch, plan="pro", used_messages=0, license_obj=_license(limit=1500, used=100))
    hold = await AgentHoldService.open_hold(_db(), USER)

    usage = b.added[0]
    assert not is_free_message(usage)
    assert hold.free_message is False
    assert hold.free_messages_remaining is None
    assert hold.available_credits == 1500 - 100 - 3
    # The free-message count is not even looked at for a paid plan.
    agent_billing_repository.count_used_messages.assert_not_awaited()


async def test_paid_plan_out_of_credits_keeps_the_old_message(monkeypatch):
    Billing(monkeypatch, plan="pro", license_obj=_license(limit=100, used=100))
    with pytest.raises(HTTPException) as exc:
        await AgentHoldService.open_hold(_db(), USER)
    assert exc.value.detail == NO_CREDITS_DETAIL


async def test_allowance_zero_turns_free_messages_off(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_FREE_MESSAGES", 0)
    b = Billing(monkeypatch, plan="free", used_messages=0, license_obj=_license(limit=0))
    with pytest.raises(HTTPException) as exc:
        await AgentHoldService.open_hold(_db(), USER)
    assert exc.value.detail == NO_CREDITS_DETAIL
    assert b.added == []


async def test_allowance_is_configurable(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_FREE_MESSAGES", 10)
    Billing(monkeypatch, plan="free", used_messages=7)
    hold = await AgentHoldService.open_hold(_db(), USER)
    assert hold.free_messages_remaining == 2


def test_used_detail_wording():
    assert free_messages_used_detail(5) == (
        "You've used your 5 free AI Assistant messages. "
        "Upgrade your plan to keep using the AI Assistant."
    )
    assert "1 free AI Assistant message." in free_messages_used_detail(1)


# --------------------------------------------------------------------------- #
# Settling a message
# --------------------------------------------------------------------------- #
def _usage(*, free: bool, held: int = 6):
    return AgentUsage(
        id=uuid.uuid4(),
        hold_key="hk-" + uuid.uuid4().hex,
        user_id=USER,
        status="holding",
        credits_held=held,
        credits_charged=0,
        max_credits=30,
        cost_usd=Decimal(0),
        multiplier=FREE_MULTIPLIER if free else Decimal("2.0"),
        credit_usd_value=Decimal("0.01"),
        expires_at=NOW + timedelta(minutes=30),
        created_date=NOW,
    )


def _settle_mocks(monkeypatch, usage, license_obj):
    monkeypatch.setattr(
        agent_billing_repository, "get_usage_by_hold_key", AsyncMock(return_value=usage)
    )
    monkeypatch.setattr(
        agent_billing_repository, "lock_active_license", AsyncMock(return_value=license_obj)
    )
    cost = MessageCost(cost_usd=Decimal("0.05"), input_tokens=1000, output_tokens=200, llm_calls=2)
    monkeypatch.setattr(
        settle_module.AgentPricingService, "price_message", AsyncMock(return_value=cost)
    )
    notify = AsyncMock()
    monkeypatch.setattr(settle_module.LicensingService, "notify_usage_thresholds", notify)
    return notify


CALLS = [LlmCallUsage(model="gpt", input_tokens=500, output_tokens=100)] * 2


async def test_free_message_settles_at_zero_and_records_cost(monkeypatch):
    usage = _usage(free=True)
    lic = _license(limit=0, used=0)
    notify = _settle_mocks(monkeypatch, usage, lic)

    result = await AgentSettleService.settle(_db(), usage.hold_key, "completed", CALLS)

    assert result.status == "settled"  # counts as one used free message
    assert result.credits_charged == 0
    assert usage.credits_charged == 0
    assert usage.cost_usd == Decimal("0.050000")
    assert usage.llm_calls == 2
    assert lic.usage_ai_credits == 0  # balance untouched
    notify.assert_not_awaited()


async def test_free_message_stopped_still_counts(monkeypatch):
    usage = _usage(free=True)
    _settle_mocks(monkeypatch, usage, _license())
    result = await AgentSettleService.settle(_db(), usage.hold_key, "stopped", CALLS)
    assert result.status == "settled"
    assert result.credits_charged == 0


async def test_failed_free_message_is_released_and_does_not_count(monkeypatch):
    usage = _usage(free=True)
    _settle_mocks(monkeypatch, usage, _license())
    result = await AgentSettleService.settle(_db(), usage.hold_key, "failed", CALLS)
    assert result.status == "released"
    assert result.credits_charged == 0


async def test_paid_message_is_still_charged(monkeypatch):
    usage = _usage(free=False)
    lic = _license(limit=1500, used=100)
    _settle_mocks(monkeypatch, usage, lic)

    result = await AgentSettleService.settle(_db(), usage.hold_key, "completed", CALLS)

    # 0.05 USD x 2.0 / 0.01 = 10 credits, capped at what was held (6).
    assert result.status == "settled"
    assert result.credits_charged == 6
    assert lic.usage_ai_credits == 106


# --------------------------------------------------------------------------- #
# Repository statements
# --------------------------------------------------------------------------- #
def _capture_db(scalar):
    db = MagicMock()
    result = MagicMock()
    result.scalar_one.return_value = scalar
    db.execute = AsyncMock(return_value=result)
    return db


def _sql(db) -> str:
    stmt = db.execute.await_args.args[0]
    return str(stmt.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))


async def test_count_used_messages_excludes_failed_and_abandoned():
    db = _capture_db(3)
    count = await agent_billing_repository.count_used_messages(db, USER, NOW)
    sql = _sql(db)

    assert count == 3
    assert "count(*)" in sql.lower()
    assert "'settled'" in sql and "'expired'" in sql
    assert "'released'" not in sql  # failed messages never count
    assert "expires_at >" in sql  # an abandoned hold past expiry does not count


async def test_sum_open_holds_skips_free_messages():
    db = _capture_db(9)
    held = await agent_billing_repository.sum_open_holds(db, USER, NOW)
    sql = _sql(db)

    assert held == 9
    assert "multiplier IS NULL" in sql
    assert "multiplier != 0" in sql


# --------------------------------------------------------------------------- #
# API contract
# --------------------------------------------------------------------------- #
@pytest.fixture
def api(monkeypatch):
    async def _get_db():
        yield _db()

    app.dependency_overrides[get_db] = _get_db
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=USER)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_open_hold_response_carries_free_fields(monkeypatch, api):
    Billing(monkeypatch, plan="free", used_messages=2)
    response = api.post("/agent/holds", json={})

    assert response.status_code == 201
    data = response.json()["data"]
    assert data["free_message"] is True
    assert data["free_messages_remaining"] == 2
    assert data["available_credits"] is None


def test_open_hold_refusal_reaches_the_portal(monkeypatch, api):
    Billing(monkeypatch, plan="free", used_messages=5)
    response = api.post("/agent/holds", json={})

    assert response.status_code == 400
    assert "free AI Assistant messages" in response.text


# --------------------------------------------------------------------------- #
# The seller's prompt (stored, never returned)
# --------------------------------------------------------------------------- #
async def test_prompt_is_stored_on_the_message(monkeypatch):
    b = Billing(monkeypatch, plan="free")
    await AgentHoldService.open_hold(_db(), USER, session_id="s-1", prompt="  make the legs wooden  ")
    assert b.added[0].prompt == "make the legs wooden"
    assert b.added[0].session_id == "s-1"


async def test_prompt_is_optional(monkeypatch):
    b = Billing(monkeypatch, plan="free")
    await AgentHoldService.open_hold(_db(), USER)
    assert b.added[0].prompt is None


def test_clean_prompt():
    assert clean_prompt(None) is None
    assert clean_prompt("   ") is None
    assert clean_prompt("a\x00b") == "ab"
    long = "x" * (PROMPT_MAX_CHARS + 500)
    assert clean_prompt(long) == "x" * PROMPT_MAX_CHARS


async def test_refused_message_stores_nothing(monkeypatch):
    b = Billing(monkeypatch, plan="free", used_messages=5)
    with pytest.raises(HTTPException):
        await AgentHoldService.open_hold(_db(), USER, prompt="hello")
    assert b.added == []


def test_api_accepts_prompt_and_never_returns_it(monkeypatch, api):
    b = Billing(monkeypatch, plan="free")
    response = api.post("/agent/holds", json={"session_id": "s-1", "prompt": "make it blue"})

    assert response.status_code == 201
    assert b.added[0].prompt == "make it blue"
    assert "prompt" not in response.json()["data"]
    assert "make it blue" not in response.text


def test_api_cuts_a_long_prompt_instead_of_refusing(monkeypatch, api):
    b = Billing(monkeypatch, plan="free")
    response = api.post("/agent/holds", json={"prompt": "y" * 20_000})
    assert response.status_code == 201
    assert len(b.added[0].prompt) == PROMPT_MAX_CHARS


def test_api_rejects_an_absurd_prompt(monkeypatch, api):
    Billing(monkeypatch, plan="free")
    response = api.post("/agent/holds", json={"prompt": "z" * 100_001})
    assert response.status_code == 422


def test_usage_list_never_returns_prompts(monkeypatch, api):
    Billing(monkeypatch, plan="free", used_messages=1)
    row = _usage(free=True)
    row.prompt = "secret prompt text"
    monkeypatch.setattr(agent_billing_repository, "list_usage_for_user", AsyncMock(return_value=[row]))
    monkeypatch.setattr(agent_billing_repository, "count_usage_for_user", AsyncMock(return_value=1))

    response = api.get("/agent/usage")
    assert response.status_code == 200
    assert "secret prompt text" not in response.text


def test_usage_list_reports_free_messages(monkeypatch, api):
    Billing(monkeypatch, plan="free", used_messages=1)
    rows = [_usage(free=True), _usage(free=False)]
    monkeypatch.setattr(
        agent_billing_repository, "list_usage_for_user", AsyncMock(return_value=rows)
    )
    monkeypatch.setattr(agent_billing_repository, "count_usage_for_user", AsyncMock(return_value=2))

    response = api.get("/agent/usage")

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["free_messages_remaining"] == 4
    assert [item["is_free"] for item in data["items"]] == [True, False]
