"""add tbl_agent_usage.prompt (what the seller typed to the AI Assistant)

Revision ID: b8e1d4a7c3f2
Revises: f3c7a9e2b1d4
Create Date: 2026-12-08 00:00:00.000000

One nullable TEXT column on the existing per-message row: the prompt the seller
typed, sent by the portal with POST /agent/holds. Internal only — no API
returns it. It sits beside the message's session_id, so a session's prompts
read back in order from the same table.

IF NOT EXISTS / IF EXISTS: the column was first added by hand on an environment,
so this revision must be a no-op where it already exists.

Purely additive and instant (no default, no table rewrite). No foreign key, so
Rivollo.AccountPurge.Job's FK assertion is unaffected; the purge job should,
however, set prompt to NULL for a purged user (the billing row itself is kept).

Written by hand: migrations/env.py refuses to autogenerate foreign keys.
"""
from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b8e1d4a7c3f2"
down_revision: Union[str, Sequence[str], None] = "f3c7a9e2b1d4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TABLE tbl_agent_usage ADD COLUMN IF NOT EXISTS prompt TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE tbl_agent_usage DROP COLUMN IF EXISTS prompt")
