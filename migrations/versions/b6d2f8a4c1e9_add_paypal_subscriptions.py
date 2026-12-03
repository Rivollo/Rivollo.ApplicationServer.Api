"""add PayPal ids to subscriptions and plan prices

Revision ID: b6d2f8a4c1e9
Revises: f3c7a9e2b1d4
Create Date: 2026-11-27 00:00:00.000000

Customers outside India can be billed through PayPal instead of Razorpay
international (USD_GATEWAY=paypal).

    tbl_subscriptions.paypal_subscription_id   PayPal's "I-..." id
    tbl_plan_prices.paypal_plan_id             PayPal's "P-..." billing plan id

Purely additive: two nullable columns and one index. No existing row changes,
and with USD_GATEWAY left at "razorpay" nothing reads either column.

After applying, set paypal_plan_id on the USD price rows, e.g.

    UPDATE tbl_plan_prices pp SET paypal_plan_id = 'P-...'
      FROM tbl_mstr_plans p
     WHERE p.id = pp.plan_id AND p.code = 'pro'
       AND pp.currency = 'USD' AND pp.billing_interval = 'monthly';

Written by hand: migrations/env.py refuses to autogenerate foreign keys.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "b6d2f8a4c1e9"
down_revision: Union[str, Sequence[str], None] = "f3c7a9e2b1d4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "tbl_subscriptions",
        sa.Column("paypal_subscription_id", sa.String(length=255), nullable=True),
    )
    # Webhooks look a subscription up by this id.
    op.create_index(
        "ix_subscriptions_paypal_subscription_id",
        "tbl_subscriptions",
        ["paypal_subscription_id"],
        postgresql_where=sa.text("paypal_subscription_id IS NOT NULL"),
    )
    op.add_column(
        "tbl_plan_prices",
        sa.Column("paypal_plan_id", sa.String(length=255), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("tbl_plan_prices", "paypal_plan_id")
    op.drop_index(
        "ix_subscriptions_paypal_subscription_id", table_name="tbl_subscriptions"
    )
    op.drop_column("tbl_subscriptions", "paypal_subscription_id")
