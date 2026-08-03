"""Add ticket assignment, SLA, and auditable timeline events.

Revision ID: 20260731_0003
Revises: 20260731_0002
Create Date: 2026-07-31
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "20260731_0003"
down_revision: str | None = "20260731_0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("tickets", sa.Column("thread_id", sa.String(length=64), nullable=True))
    op.add_column("tickets", sa.Column("assignee_team", sa.String(length=64), nullable=True))
    op.add_column("tickets", sa.Column("assigned_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("tickets", sa.Column("sla_due_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column(
        "tickets",
        sa.Column(
            "escalation_level",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
    )
    op.create_index(op.f("ix_tickets_thread_id"), "tickets", ["thread_id"], unique=False)
    op.create_index(
        op.f("ix_tickets_assignee_team"), "tickets", ["assignee_team"], unique=False
    )
    op.create_index(op.f("ix_tickets_sla_due_at"), "tickets", ["sla_due_at"], unique=False)

    op.create_table(
        "ticket_events",
        sa.Column("event_id", sa.String(length=64), nullable=False),
        sa.Column("ticket_id", sa.String(length=64), nullable=False),
        sa.Column("event_type", sa.String(length=32), nullable=False),
        sa.Column("actor_type", sa.String(length=32), nullable=False),
        sa.Column("actor_id", sa.String(length=64), nullable=True),
        sa.Column("from_status", sa.String(length=32), nullable=True),
        sa.Column("to_status", sa.String(length=32), nullable=True),
        sa.Column("details", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["ticket_id"], ["tickets.ticket_id"], name="fk_ticket_events_ticket_id_tickets"
        ),
        sa.PrimaryKeyConstraint("event_id"),
    )
    op.create_index(
        op.f("ix_ticket_events_ticket_id"), "ticket_events", ["ticket_id"], unique=False
    )
    op.create_index(
        op.f("ix_ticket_events_event_type"), "ticket_events", ["event_type"], unique=False
    )
    op.create_index(
        op.f("ix_ticket_events_created_at"), "ticket_events", ["created_at"], unique=False
    )


def downgrade() -> None:
    op.drop_table("ticket_events")
    op.drop_index(op.f("ix_tickets_sla_due_at"), table_name="tickets")
    op.drop_index(op.f("ix_tickets_assignee_team"), table_name="tickets")
    op.drop_index(op.f("ix_tickets_thread_id"), table_name="tickets")
    op.drop_column("tickets", "escalation_level")
    op.drop_column("tickets", "sla_due_at")
    op.drop_column("tickets", "assigned_at")
    op.drop_column("tickets", "assignee_team")
    op.drop_column("tickets", "thread_id")
