"""Credit holds for 3D Agent chat messages ("taxi meter").

A message does not reserve a fixed cap up front. It opens a hold of one chunk
(AGENT_HOLD_CHUNK_CREDITS) and, while it runs, the agent asks to extend the
hold one chunk at a time before an LLM call it could not otherwise cover.
Settling (charging the actual credits and releasing the rest) is a later step.

Overdraft (product decision, 2026-11-27): a message that was allowed to start
is allowed to finish. A seller with ANY credit left (available >= 1) can send a
message, and its hold is extended even when the balance cannot cover the next
chunk — so the last message may take usage_ai_credits past the limit. The
balance is then negative, every later message (and product creation) is
refused until credits are added, and a renewal carries the overdraft into the
new period (carry_over_ai_credit_overdraft in licensing_service). The only
extension refusal left for a seller with a plan is the per-message cap,
AGENT_MAX_CREDITS_PER_MESSAGE, which also bounds how far one message can
overdraw.

    available = limit_max_ai_credits - usage_ai_credits - credits held by the
                seller's running messages            (limit None = unlimited)

Concurrency: every open / extend takes ``SELECT ... FOR UPDATE`` on the
seller's licence row FIRST, then reads the open holds, then writes. Two
messages from one seller therefore serialise and can never both spend the same
credits. Settling takes the same lock in the same order.

Refusing to OPEN is an HTTP error (the portal shows it before anything runs).
Refusing to EXTEND is a normal result (``granted=False`` with a reason): the
agent expects it and stops gracefully.

Free messages (product decision, 2026-12-07): a seller on the free plan gets
AGENT_FREE_MESSAGES messages at no charge, once per account. A free message
skips the credit check, is recorded with multiplier 0 (billed at zero — that is
how settle recognises it, and its hold is not subtracted from real credits),
and still records its tokens and cost. The allowance is counted live from
tbl_agent_usage (repo.count_used_messages) under the licence lock, so there is
no counter to drift and two messages cannot both take the last free one. Once
it is used up the seller needs credits like anyone else; a free plan has none,
so the refusal tells them to upgrade.
"""

from __future__ import annotations

import logging
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Optional

from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.database.agent_billing_repo import agent_billing_repository as repo
from app.models.agent_billing import AgentUsage
from app.services.licensing_service import LicensingService

logger = logging.getLogger(__name__)

STATUS_HOLDING = "holding"
FREE_PLAN_CODE = "free"
# Recorded on a free message's row: billed at zero.
FREE_MULTIPLIER = Decimal(0)
# Longest prompt stored; anything longer is cut, never refused.
PROMPT_MAX_CHARS = 10_000

# Extension refusals the agent turns into a message to the seller.
REASON_INSUFFICIENT_CREDITS = "insufficient_credits"
REASON_MESSAGE_LIMIT = "message_limit"

BILLING_DISABLED_DETAIL = "The AI Assistant is not available right now."
NO_PLAN_DETAIL = "You need an active plan to use the AI Assistant."
NO_CREDITS_DETAIL = (
    "Not enough AI credits. You have no AI credits left to send a message "
    "to the AI Assistant."
)
HOLD_NOT_FOUND_DETAIL = "Credit hold not found."
HOLD_CLOSED_DETAIL = "This credit hold is no longer open."


def free_messages_used_detail(allowance: int) -> str:
    """The refusal a free-plan seller sees once the free messages are used."""
    noun = "message" if allowance == 1 else "messages"
    return (
        f"You've used your {allowance} free AI Assistant {noun}. "
        "Upgrade your plan to keep using the AI Assistant."
    )


def clean_prompt(prompt: Optional[str]) -> Optional[str]:
    """The prompt as stored: surrounding whitespace removed, cut to
    PROMPT_MAX_CHARS, and None when nothing is left. NUL characters are
    dropped because PostgreSQL text cannot hold them."""
    if prompt is None:
        return None
    text = prompt.replace("\x00", "").strip()
    return text[:PROMPT_MAX_CHARS] or None


def is_free_message(usage: AgentUsage) -> bool:
    """True for a message opened as a free one (recorded with multiplier 0)."""
    return usage.multiplier is not None and Decimal(usage.multiplier) == FREE_MULTIPLIER


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True)
class HoldState:
    """A hold as the caller needs it."""

    hold_key: str
    credits_held: int
    max_credits: int
    # Credits the seller can still use after this hold; None = unlimited plan
    # or a free message.
    available_credits: Optional[int]
    expires_at: datetime
    # True when this message is one of the free-plan free messages.
    free_message: bool = False
    # Free messages left after this one; None = not on the free plan (or the
    # allowance is off).
    free_messages_remaining: Optional[int] = None


@dataclass(frozen=True)
class ExtendResult:
    granted: bool
    hold: HoldState
    # Why an extension was refused (REASON_*); None when granted.
    reason: Optional[str] = None


class AgentHoldService:
    """Opens and extends AI Assistant credit holds."""

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def require_enabled() -> None:
        """404 while ENABLE_AGENT_BILLING is off (the tables may not exist)."""
        if not settings.ENABLE_AGENT_BILLING:
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail=BILLING_DISABLED_DETAIL)

    @staticmethod
    async def _available(db: AsyncSession, license_obj, user_id: uuid.UUID, now: datetime) -> Optional[int]:
        """Credits free to hold right now; None = unlimited plan. Call under the
        licence lock."""
        limit = license_obj.limit_max_ai_credits
        if limit is None:
            return None
        used = int(license_obj.usage_ai_credits or 0)
        held = await repo.sum_open_holds(db, user_id, now)
        return max(int(limit) - used - held, 0)

    @staticmethod
    def _state(
        usage: AgentUsage,
        available: Optional[int],
        free_messages_remaining: Optional[int] = None,
    ) -> HoldState:
        return HoldState(
            hold_key=usage.hold_key,
            credits_held=int(usage.credits_held),
            max_credits=int(usage.max_credits),
            available_credits=available,
            expires_at=usage.expires_at,
            free_message=is_free_message(usage),
            free_messages_remaining=free_messages_remaining,
        )

    @staticmethod
    async def free_messages_remaining(
        db: AsyncSession, user_id: uuid.UUID, now: Optional[datetime] = None
    ) -> Optional[int]:
        """Free messages a free-plan seller has left; None when the seller is
        not on the free plan or the allowance is off. Opening a hold calls this
        under the licence lock."""
        allowance = int(settings.AGENT_FREE_MESSAGES)
        if allowance <= 0:
            return None
        if await LicensingService.get_user_plan_code(db, user_id) != FREE_PLAN_CODE:
            return None
        used = await repo.count_used_messages(db, user_id, now or _utcnow())
        return max(allowance - used, 0)

    # ------------------------------------------------------------------ #
    # Open
    # ------------------------------------------------------------------ #
    @staticmethod
    async def open_hold(
        db: AsyncSession,
        user_id: uuid.UUID,
        *,
        product_id: Optional[uuid.UUID] = None,
        session_id: Optional[str] = None,
        agent_model_id: Optional[str] = None,
        mode: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> HoldState:
        """Start a message: hold its first chunk. Raises 400 when the seller has
        no credits left, 404 when agent billing is disabled. Commits.

        One credit is enough to start: the hold may be larger than the balance
        (see "Overdraft" in the module docstring). ``prompt`` (what the seller
        typed) is stored on the row as given, cut to PROMPT_MAX_CHARS; a
        refused message creates no row, so its prompt is not stored."""
        AgentHoldService.require_enabled()
        now = _utcnow()
        max_credits = int(settings.AGENT_MAX_CREDITS_PER_MESSAGE)
        chunk = min(int(settings.AGENT_HOLD_CHUNK_CREDITS), max_credits)

        license_obj = await repo.lock_active_license(db, user_id)
        if license_obj is None:
            await db.rollback()
            raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=NO_PLAN_DETAIL)

        # Free-plan allowance first, counted under the licence lock just taken.
        free_left = await AgentHoldService.free_messages_remaining(db, user_id, now)
        free = bool(free_left)  # None (not free plan) or 0 (used up) -> paid path

        available: Optional[int] = None
        if not free:
            available = await AgentHoldService._available(db, license_obj, user_id, now)
            if available is not None and available <= 0:
                await db.rollback()
                detail = (
                    free_messages_used_detail(int(settings.AGENT_FREE_MESSAGES))
                    if free_left == 0
                    else NO_CREDITS_DETAIL
                )
                raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=detail)

        usage = AgentUsage(
            hold_key=secrets.token_urlsafe(24),
            user_id=user_id,
            product_id=product_id,
            session_id=session_id,
            agent_model_id=agent_model_id,
            mode=mode,
            prompt=clean_prompt(prompt),
            status=STATUS_HOLDING,
            credits_held=chunk,
            credits_charged=0,
            max_credits=max_credits,
            multiplier=(
                FREE_MULTIPLIER if free else Decimal(str(settings.AGENT_BILLING_MULTIPLIER))
            ),
            credit_usd_value=Decimal(str(settings.AGENT_CREDIT_USD_VALUE)),
            expires_at=now + timedelta(minutes=int(settings.AGENT_HOLD_TTL_MINUTES)),
            created_by=user_id,
        )
        repo.add_usage(db, usage)
        await db.commit()

        if free:
            return AgentHoldService._state(usage, None, free_messages_remaining=free_left - 1)
        remaining = None if available is None else max(available - chunk, 0)
        return AgentHoldService._state(usage, remaining, free_messages_remaining=free_left)

    # ------------------------------------------------------------------ #
    # Extend
    # ------------------------------------------------------------------ #
    @staticmethod
    async def extend_hold(db: AsyncSession, hold_key: str) -> ExtendResult:
        """Add one chunk to a running message's hold, or refuse with a reason.

        Raises 404 for an unknown hold and 409 for one that is no longer open
        (settled, released, expired, or past its expiry time). Commits when it
        grants; a refusal changes nothing. Never refused for the balance alone
        (the message may overdraw it); only for the per-message cap, or when
        the seller's plan ended mid-message.
        """
        AgentHoldService.require_enabled()
        now = _utcnow()

        # Find the owner without a lock, then lock in the fixed order:
        # licence first, usage row second (the same order open and settle use).
        found = await repo.get_usage_by_hold_key(db, hold_key)
        if found is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail=HOLD_NOT_FOUND_DETAIL)
        user_id = found.user_id

        license_obj = await repo.lock_active_license(db, user_id)
        usage = await repo.get_usage_by_hold_key(db, hold_key, for_update=True)
        if usage is None:
            await db.rollback()
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail=HOLD_NOT_FOUND_DETAIL)
        if usage.status != STATUS_HOLDING or _as_aware(usage.expires_at) <= now:
            await db.rollback()
            raise HTTPException(status.HTTP_409_CONFLICT, detail=HOLD_CLOSED_DETAIL)

        # Refusals build their result BEFORE rolling back: a rollback expires
        # the loaded rows, and reading them afterwards would hit the database.
        if license_obj is None:
            # Plan ended mid-message: nothing more can be held.
            refused = ExtendResult(
                granted=False,
                hold=AgentHoldService._state(usage, 0),
                reason=REASON_INSUFFICIENT_CREDITS,
            )
            await db.rollback()
            return refused

        available = await AgentHoldService._available(db, license_obj, user_id, now)
        chunk = min(
            int(settings.AGENT_HOLD_CHUNK_CREDITS),
            int(usage.max_credits) - int(usage.credits_held),
        )
        # A running message is never stopped for credits: it may overdraw the
        # balance (module docstring, "Overdraft"). Only the per-message cap
        # stops it.
        if chunk <= 0:
            refused = ExtendResult(
                granted=False,
                hold=AgentHoldService._state(usage, available),
                reason=REASON_MESSAGE_LIMIT,
            )
            await db.rollback()
            return refused

        usage.credits_held = int(usage.credits_held) + chunk
        usage.updated_date = now
        await db.commit()

        remaining = None if available is None else max(available - chunk, 0)
        return ExtendResult(granted=True, hold=AgentHoldService._state(usage, remaining))


agent_hold_service = AgentHoldService()
