"""Add payment transactions and bind refunds to exact duplicate payments.

Revision ID: 20260731_0002
Revises: 20260730_0001
Create Date: 2026-07-31
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "20260731_0002"
down_revision: str | None = "20260730_0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "payment_transactions",
        sa.Column("payment_id", sa.String(length=64), nullable=False),
        sa.Column("order_id", sa.String(length=64), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("provider_reference", sa.String(length=128), nullable=False),
        sa.Column("amount", sa.Float(), nullable=False),
        sa.Column("currency", sa.String(length=8), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("paid_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["order_id"], ["orders.order_id"], name="fk_payment_transactions_order_id_orders"
        ),
        sa.PrimaryKeyConstraint("payment_id"),
        sa.UniqueConstraint(
            "provider_reference", name="uq_payment_transactions_provider_reference"
        ),
    )
    op.create_index(
        op.f("ix_payment_transactions_order_id"),
        "payment_transactions",
        ["order_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_payment_transactions_status"),
        "payment_transactions",
        ["status"],
        unique=False,
    )
    op.create_index(
        op.f("ix_payment_transactions_paid_at"),
        "payment_transactions",
        ["paid_at"],
        unique=False,
    )

    op.add_column("tickets", sa.Column("order_id", sa.String(length=64), nullable=True))
    op.create_index(op.f("ix_tickets_order_id"), "tickets", ["order_id"], unique=False)
    op.create_foreign_key(
        "fk_tickets_order_id_orders", "tickets", "orders", ["order_id"], ["order_id"]
    )

    op.add_column("refunds", sa.Column("payment_id", sa.String(length=64), nullable=True))
    op.create_index(op.f("ix_refunds_payment_id"), "refunds", ["payment_id"], unique=False)
    op.create_foreign_key(
        "fk_refunds_payment_id_payment_transactions",
        "refunds",
        "payment_transactions",
        ["payment_id"],
        ["payment_id"],
    )


def downgrade() -> None:
    op.drop_constraint(
        "fk_refunds_payment_id_payment_transactions", "refunds", type_="foreignkey"
    )
    op.drop_index(op.f("ix_refunds_payment_id"), table_name="refunds")
    op.drop_column("refunds", "payment_id")

    op.drop_constraint("fk_tickets_order_id_orders", "tickets", type_="foreignkey")
    op.drop_index(op.f("ix_tickets_order_id"), table_name="tickets")
    op.drop_column("tickets", "order_id")

    op.drop_table("payment_transactions")
