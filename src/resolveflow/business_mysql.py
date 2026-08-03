"""MySQL-backed business repository for ResolveFlow.

The module is imported only when ``BUSINESS_BACKEND=mysql`` so the lightweight
JSON backend remains usable for offline tests and evaluation.
"""

import json
from datetime import UTC, datetime
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
    select,
)
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from core.settings import settings
from resolveflow.models import (
    ApprovalRequest,
    EvidenceReference,
    ResolutionResult,
    SupportTicket,
    ToolAction,
)

DEFAULT_BUSINESS_PATH = Path("data/resolveflow_business.json")


class Base(DeclarativeBase):
    pass


class CustomerRow(Base):
    __tablename__ = "customers"

    customer_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    display_name: Mapped[str | None] = mapped_column(String(128))
    account_status: Mapped[str] = mapped_column(String(32))
    login_locked: Mapped[bool] = mapped_column(Boolean, default=False)
    tenant: Mapped[str] = mapped_column(String(64))
    role: Mapped[str] = mapped_column(String(32))
    plan: Mapped[str] = mapped_column(String(32))
    subscription_status: Mapped[str] = mapped_column(String(32))
    entitlement_status: Mapped[str] = mapped_column(String(32))


class OrderRow(Base):
    __tablename__ = "orders"

    order_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.customer_id"), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    amount: Mapped[float] = mapped_column(Float)
    currency: Mapped[str] = mapped_column(String(8))
    duplicate_charge: Mapped[bool] = mapped_column(Boolean, default=False)


class PaymentTransactionRow(Base):
    __tablename__ = "payment_transactions"

    payment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("orders.order_id"), index=True)
    provider: Mapped[str] = mapped_column(String(64))
    provider_reference: Mapped[str] = mapped_column(String(128), unique=True)
    amount: Mapped[float] = mapped_column(Float)
    currency: Mapped[str] = mapped_column(String(8))
    status: Mapped[str] = mapped_column(String(32), index=True)
    paid_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class ServiceRow(Base):
    __tablename__ = "service_statuses"

    service: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(32))
    incident_id: Mapped[str | None] = mapped_column(String(64))
    updated_at: Mapped[str] = mapped_column(String(40))


class TicketRow(Base):
    __tablename__ = "tickets"

    ticket_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    thread_id: Mapped[str | None] = mapped_column(String(64), index=True)
    customer_id: Mapped[str] = mapped_column(String(64), index=True)
    subject: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(32), index=True)
    priority: Mapped[str] = mapped_column(String(32), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    product: Mapped[str | None] = mapped_column(String(128))
    product_version: Mapped[str | None] = mapped_column(String(64))
    order_id: Mapped[str | None] = mapped_column(
        ForeignKey("orders.order_id"), index=True
    )
    assignee_team: Mapped[str | None] = mapped_column(String(64), index=True)
    assigned_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    sla_due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    escalation_level: Mapped[int] = mapped_column(Integer, default=0)
    error_codes: Mapped[list[str]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class TicketEventRow(Base):
    __tablename__ = "ticket_events"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    ticket_id: Mapped[str] = mapped_column(
        ForeignKey("tickets.ticket_id"), index=True
    )
    event_type: Mapped[str] = mapped_column(String(32), index=True)
    actor_type: Mapped[str] = mapped_column(String(32))
    actor_id: Mapped[str | None] = mapped_column(String(64))
    from_status: Mapped[str | None] = mapped_column(String(32))
    to_status: Mapped[str | None] = mapped_column(String(32))
    details: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class ApprovalRow(Base):
    __tablename__ = "approvals"

    approval_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    ticket_id: Mapped[str] = mapped_column(ForeignKey("tickets.ticket_id"), index=True)
    action_id: Mapped[str] = mapped_column(String(64), index=True)
    reason: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(32), index=True)
    reviewer_id: Mapped[str | None] = mapped_column(String(64))
    note: Mapped[str | None] = mapped_column(Text)
    requested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class RefundRow(Base):
    __tablename__ = "refunds"

    refund_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    approval_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("orders.order_id"), index=True)
    payment_id: Mapped[str | None] = mapped_column(
        ForeignKey("payment_transactions.payment_id"), index=True
    )
    amount: Mapped[float] = mapped_column(Float)
    currency: Mapped[str] = mapped_column(String(8))
    status: Mapped[str] = mapped_column(String(32))


class ToolExecutionRow(Base):
    __tablename__ = "tool_executions"

    action_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    ticket_id: Mapped[str] = mapped_column(String(64), index=True)
    tool_name: Mapped[str] = mapped_column(String(64), index=True)
    risk_level: Mapped[str] = mapped_column(String(32))
    requires_approval: Mapped[bool] = mapped_column(Boolean)
    status: Mapped[str] = mapped_column(String(32), index=True)
    arguments: Mapped[dict[str, Any]] = mapped_column(JSON)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    error: Mapped[str | None] = mapped_column(Text)


class ResolutionRow(Base):
    __tablename__ = "resolutions"

    ticket_id: Mapped[str] = mapped_column(ForeignKey("tickets.ticket_id"), primary_key=True)
    summary: Mapped[str] = mapped_column(Text)
    customer_reply: Mapped[str] = mapped_column(Text)
    recommended_actions: Mapped[list[str]] = mapped_column(JSON)
    evidence: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    confidence: Mapped[float] = mapped_column(Float)
    needs_human_review: Mapped[bool] = mapped_column(Boolean)
    resolved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


def mysql_url() -> str:
    return URL.create(
        drivername="mysql+asyncmy",
        username=settings.MYSQL_USER,
        password=settings.MYSQL_PASSWORD.get_secret_value(),
        host=settings.MYSQL_HOST,
        port=settings.MYSQL_PORT,
        database=settings.MYSQL_DB,
        query={"charset": "utf8mb4"},
    ).render_as_string(hide_password=False)


class MySQLBusinessGateway:
    def __init__(self, engine: AsyncEngine):
        self.engine = engine
        self.sessions = async_sessionmaker(engine, expire_on_commit=False)

    async def initialize(self, seed_path: Path = DEFAULT_BUSINESS_PATH) -> None:
        """Seed reference data after Alembic has prepared the schema."""
        await self.seed(seed_path)

    async def seed(self, path: Path = DEFAULT_BUSINESS_PATH) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        async with self.sessions.begin() as session:
            for record in data.get("customers", []):
                if await session.get(CustomerRow, record["customer_id"]) is None:
                    session.add(CustomerRow(**record))
            for record in data.get("orders", []):
                if await session.get(OrderRow, record["order_id"]) is None:
                    session.add(OrderRow(**record))
            for record in data.get("payments", []):
                if await session.get(PaymentTransactionRow, record["payment_id"]) is None:
                    values = dict(record)
                    values["paid_at"] = datetime.fromisoformat(values["paid_at"])
                    session.add(PaymentTransactionRow(**values))
            for record in data.get("services", []):
                if await session.get(ServiceRow, record["service"]) is None:
                    session.add(ServiceRow(**record))

    async def _customer(self, session: AsyncSession, customer_id: str) -> CustomerRow:
        customer = await session.get(CustomerRow, customer_id)
        if customer is None:
            from resolveflow.business import BusinessToolError

            raise BusinessToolError(f"Customer not found: {customer_id}")
        return customer

    async def lookup_subscription(self, customer_id: str) -> dict[str, Any]:
        async with self.sessions() as session:
            customer = await self._customer(session, customer_id)
            rows = (
                await session.scalars(select(OrderRow).where(OrderRow.customer_id == customer_id))
            ).all()
            return {
                "customer_id": customer_id,
                "plan": customer.plan,
                "subscription_status": customer.subscription_status,
                "entitlement_status": customer.entitlement_status,
                "orders": [
                    {
                        "order_id": row.order_id,
                        "customer_id": row.customer_id,
                        "status": row.status,
                        "amount": row.amount,
                        "currency": row.currency,
                        "duplicate_charge": row.duplicate_charge,
                    }
                    for row in rows
                ],
            }

    async def list_customer_orders(self, customer_id: str) -> dict[str, Any]:
        async with self.sessions() as session:
            await self._customer(session, customer_id)
            rows = (
                await session.scalars(
                    select(OrderRow)
                    .where(OrderRow.customer_id == customer_id)
                    .order_by(OrderRow.order_id.desc())
                )
            ).all()
            orders = [
                {
                    "order_id": row.order_id,
                    "customer_id": row.customer_id,
                    "status": row.status,
                    "amount": row.amount,
                    "currency": row.currency,
                    "duplicate_charge": row.duplicate_charge,
                }
                for row in rows
            ]
            return {"customer_id": customer_id, "count": len(orders), "orders": orders}

    async def lookup_account(self, customer_id: str) -> dict[str, Any]:
        async with self.sessions() as session:
            customer = await self._customer(session, customer_id)
            return {
                "customer_id": customer.customer_id,
                "account_status": customer.account_status,
                "login_locked": customer.login_locked,
                "tenant": customer.tenant,
                "role": customer.role,
            }

    async def inspect_service_status(self, service: str = "resolveflow-cloud") -> dict[str, Any]:
        async with self.sessions() as session:
            record = await session.get(ServiceRow, service)
            if record is None:
                from resolveflow.business import BusinessToolError

                raise BusinessToolError(f"Service not found: {service}")
            return {
                "service": record.service,
                "status": record.status,
                "incident_id": record.incident_id,
                "updated_at": record.updated_at,
            }

    async def search_support_policy(self, evidence: list[EvidenceReference]) -> dict[str, Any]:
        return {
            "matches": len(evidence),
            "documents": [item.document_id for item in evidence],
            "top_score": evidence[0].score if evidence else 0.0,
        }

    @staticmethod
    async def _persist_event(
        session: AsyncSession,
        *,
        ticket_id: str,
        event_type: str,
        created_at: datetime,
        actor_type: str = "agent",
        actor_id: str | None = "resolveflow-agent",
        from_status: str | None = None,
        to_status: str | None = None,
        details: dict[str, Any] | None = None,
        discriminator: str = "",
    ) -> None:
        idempotency_key = discriminator or created_at.isoformat()
        event_seed = f"{ticket_id}|{event_type}|{idempotency_key}".encode()
        values = {
            "event_id": f"event-{sha256(event_seed).hexdigest()[:16]}",
            "ticket_id": ticket_id,
            "event_type": event_type,
            "actor_type": actor_type,
            "actor_id": actor_id,
            "from_status": from_status,
            "to_status": to_status,
            "details": details or {},
            "created_at": created_at,
        }
        statement = mysql_insert(TicketEventRow).values(**values)
        await session.execute(
            statement.on_duplicate_key_update(event_id=statement.inserted.event_id)
        )

    async def issue_refund(
        self, customer_id: str, order_id: str, approval_id: str
    ) -> dict[str, Any]:
        async with self.sessions.begin() as session:
            await self._customer(session, customer_id)
            order = await session.scalar(
                select(OrderRow)
                .where(
                    OrderRow.order_id == order_id,
                    OrderRow.customer_id == customer_id,
                    OrderRow.status == "paid",
                )
                .with_for_update()
            )
            from resolveflow.business import BusinessToolError

            if order is None:
                raise BusinessToolError(
                    f"Paid order not found for customer: {customer_id}, order: {order_id}"
                )
            existing = await session.scalar(
                select(RefundRow).where(RefundRow.approval_id == approval_id)
            )
            if existing is not None:
                if existing.order_id != order_id:
                    raise BusinessToolError(
                        f"Approval {approval_id} is already bound to order: {existing.order_id}"
                    )
                return self._refund_dict(existing)
            payments = (
                await session.scalars(
                    select(PaymentTransactionRow)
                    .where(
                        PaymentTransactionRow.order_id == order_id,
                        PaymentTransactionRow.status == "settled",
                        PaymentTransactionRow.amount == order.amount,
                        PaymentTransactionRow.currency == order.currency,
                    )
                    .order_by(
                        PaymentTransactionRow.paid_at,
                        PaymentTransactionRow.payment_id,
                    )
                    .with_for_update()
                )
            ).all()
            if len(payments) < 2:
                raise BusinessToolError(
                    f"Refund requires two matching settled payments for order: {order_id}"
                )
            duplicate_payment = payments[-1]
            refund_id = (
                "refund-"
                + sha256(
                    f"{order_id}|{duplicate_payment.payment_id}|{approval_id}".encode()
                ).hexdigest()[:12]
            )
            refund = RefundRow(
                refund_id=refund_id,
                approval_id=approval_id,
                order_id=order_id,
                payment_id=duplicate_payment.payment_id,
                amount=duplicate_payment.amount,
                currency=duplicate_payment.currency,
                status="approved_for_processing",
            )
            session.add(refund)
            await session.flush()
            return self._refund_dict(refund)

    @staticmethod
    def _refund_dict(refund: RefundRow) -> dict[str, Any]:
        return {
            "refund_id": refund.refund_id,
            "order_id": refund.order_id,
            "payment_id": refund.payment_id,
            "amount": refund.amount,
            "currency": refund.currency,
            "status": refund.status,
            "approval_id": refund.approval_id,
        }

    async def execute(
        self, action: ToolAction, evidence: list[EvidenceReference]
    ) -> dict[str, Any]:
        from resolveflow.business import execute_gateway_action

        return await execute_gateway_action(self, action, evidence)

    async def persist_ticket(self, ticket: SupportTicket) -> None:
        values = ticket.model_dump(mode="python")
        statement = mysql_insert(TicketRow).values(**values)
        update = {key: statement.inserted[key] for key in values if key != "ticket_id"}
        async with self.sessions.begin() as session:
            existing = await session.get(TicketRow, ticket.ticket_id)
            previous_status = existing.status if existing is not None else None
            previous_team = existing.assignee_team if existing is not None else None
            await session.execute(statement.on_duplicate_key_update(**update))
            if existing is None:
                await self._persist_event(
                    session,
                    ticket_id=ticket.ticket_id,
                    event_type="ticket_created",
                    created_at=ticket.updated_at,
                    to_status=ticket.status.value,
                    details={
                        "category": ticket.category.value,
                        "priority": ticket.priority.value,
                        "subject": ticket.subject,
                    },
                )
            elif previous_status != ticket.status.value:
                await self._persist_event(
                    session,
                    ticket_id=ticket.ticket_id,
                    event_type="status_changed",
                    created_at=ticket.updated_at,
                    from_status=previous_status,
                    to_status=ticket.status.value,
                )
            if ticket.assignee_team and previous_team != ticket.assignee_team:
                await self._persist_event(
                    session,
                    ticket_id=ticket.ticket_id,
                    event_type="ticket_assigned",
                    created_at=ticket.updated_at,
                    details={
                        "from_team": previous_team,
                        "assignee_team": ticket.assignee_team,
                        "sla_due_at": ticket.sla_due_at.isoformat()
                        if ticket.sla_due_at
                        else None,
                    },
                    discriminator=ticket.assignee_team,
                )

    async def persist_approval(self, ticket_id: str, approval: ApprovalRequest) -> None:
        values = approval.model_dump(mode="python") | {"ticket_id": ticket_id}
        statement = mysql_insert(ApprovalRow).values(**values)
        update = {key: statement.inserted[key] for key in values if key != "approval_id"}
        async with self.sessions.begin() as session:
            await session.execute(statement.on_duplicate_key_update(**update))
            await self._persist_event(
                session,
                ticket_id=ticket_id,
                event_type=f"approval_{approval.status.value}",
                created_at=approval.decided_at or approval.requested_at,
                actor_type="reviewer" if approval.reviewer_id else "agent",
                actor_id=approval.reviewer_id or "resolveflow-agent",
                details={
                    "approval_id": approval.approval_id,
                    "action_id": approval.action_id,
                    "note": approval.note,
                },
                discriminator=approval.approval_id,
            )

    async def persist_action(self, ticket_id: str, action: ToolAction) -> None:
        values = action.model_dump(mode="json") | {"ticket_id": ticket_id}
        statement = mysql_insert(ToolExecutionRow).values(**values)
        update = {key: statement.inserted[key] for key in values if key != "action_id"}
        async with self.sessions.begin() as session:
            await session.execute(statement.on_duplicate_key_update(**update))
            await self._persist_event(
                session,
                ticket_id=ticket_id,
                event_type=f"action_{action.status.value}",
                created_at=datetime.now(UTC),
                details={
                    "action_id": action.action_id,
                    "tool_name": action.tool_name,
                    "error": action.error,
                },
                discriminator=f"{action.action_id}|{action.status.value}",
            )

    async def persist_resolution(self, resolution: ResolutionResult) -> None:
        values = resolution.model_dump(mode="json")
        values["resolved_at"] = resolution.resolved_at
        statement = mysql_insert(ResolutionRow).values(**values)
        update = {key: statement.inserted[key] for key in values if key != "ticket_id"}
        async with self.sessions.begin() as session:
            await session.execute(statement.on_duplicate_key_update(**update))
            await self._persist_event(
                session,
                ticket_id=resolution.ticket_id,
                event_type="resolution_saved",
                created_at=resolution.resolved_at,
                details={
                    "confidence": resolution.confidence,
                    "needs_human_review": resolution.needs_human_review,
                },
            )

    async def get_ticket_by_thread(self, thread_id: str) -> dict[str, Any] | None:
        async with self.sessions() as session:
            ticket = await session.scalar(
                select(TicketRow)
                .where(TicketRow.thread_id == thread_id)
                .order_by(TicketRow.created_at.desc())
            )
            if ticket is None:
                return None
            events = (
                await session.scalars(
                    select(TicketEventRow)
                    .where(TicketEventRow.ticket_id == ticket.ticket_id)
                    .order_by(TicketEventRow.created_at, TicketEventRow.event_id)
                )
            ).all()
            return {
                "ticket_id": ticket.ticket_id,
                "thread_id": ticket.thread_id,
                "customer_id": ticket.customer_id,
                "subject": ticket.subject,
                "category": ticket.category,
                "priority": ticket.priority,
                "status": ticket.status,
                "order_id": ticket.order_id,
                "assignee_team": ticket.assignee_team,
                "assigned_at": ticket.assigned_at,
                "sla_due_at": ticket.sla_due_at,
                "escalation_level": ticket.escalation_level,
                "created_at": ticket.created_at,
                "updated_at": ticket.updated_at,
                "events": [
                    {
                        "event_id": event.event_id,
                        "event_type": event.event_type,
                        "actor_type": event.actor_type,
                        "actor_id": event.actor_id,
                        "from_status": event.from_status,
                        "to_status": event.to_status,
                        "details": event.details,
                        "created_at": event.created_at,
                    }
                    for event in events
                ],
            }

    async def get_ticket_by_id(self, ticket_id: str) -> dict[str, Any] | None:
        async with self.sessions() as session:
            ticket = await session.get(TicketRow, ticket_id)
            if ticket is None:
                return None
            return {
                "ticket_id": ticket.ticket_id,
                "thread_id": ticket.thread_id,
                "customer_id": ticket.customer_id,
                "status": ticket.status,
                "order_id": ticket.order_id,
                "subject": ticket.subject,
            }

    @staticmethod
    def _ticket_queue_dict(ticket: TicketRow) -> dict[str, Any]:
        return {
            "ticket_id": ticket.ticket_id,
            "thread_id": ticket.thread_id,
            "customer_id": ticket.customer_id,
            "subject": ticket.subject,
            "category": ticket.category,
            "priority": ticket.priority,
            "status": ticket.status,
            "order_id": ticket.order_id,
            "assignee_team": ticket.assignee_team,
            "sla_due_at": ticket.sla_due_at,
            "escalation_level": ticket.escalation_level,
            "updated_at": ticket.updated_at,
        }

    async def list_tickets(
        self,
        *,
        status: str | None = None,
        assignee_team: str | None = None,
        priority: str | None = None,
        overdue: bool | None = None,
        limit: int = 50,
        offset: int = 0,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        now = now or datetime.now(UTC)
        terminal_statuses = {"resolved", "closed"}
        conditions: list[Any] = []
        if status:
            conditions.append(TicketRow.status == status)
        if assignee_team:
            conditions.append(TicketRow.assignee_team == assignee_team)
        if priority:
            conditions.append(TicketRow.priority == priority)
        if overdue is True:
            conditions.extend(
                [
                    TicketRow.sla_due_at.is_not(None),
                    TicketRow.sla_due_at < now,
                    TicketRow.status.not_in(terminal_statuses),
                ]
            )
        async with self.sessions() as session:
            total = await session.scalar(
                select(func.count()).select_from(TicketRow).where(*conditions)
            )
            rows = (
                await session.scalars(
                    select(TicketRow)
                    .where(*conditions)
                    .order_by(
                        TicketRow.sla_due_at.is_(None),
                        TicketRow.sla_due_at,
                        TicketRow.updated_at.desc(),
                    )
                    .limit(limit)
                    .offset(offset)
                )
            ).all()
            return {
                "items": [self._ticket_queue_dict(ticket) for ticket in rows],
                "total": int(total or 0),
                "limit": limit,
                "offset": offset,
            }

    async def operations_overview(
        self, now: datetime | None = None
    ) -> dict[str, Any]:
        now = now or datetime.now(UTC)
        terminal_statuses = {"resolved", "closed"}
        async with self.sessions() as session:
            rows = (
                await session.scalars(
                    select(TicketRow).where(TicketRow.status.not_in(terminal_statuses))
                )
            ).all()
        workloads: dict[str, dict[str, int | str]] = {}
        overdue_count = 0
        for ticket in rows:
            team = ticket.assignee_team or "unassigned"
            workload = workloads.setdefault(
                team,
                {"assignee_team": team, "open_count": 0, "overdue_count": 0},
            )
            workload["open_count"] = int(workload["open_count"]) + 1
            due_at = ticket.sla_due_at
            if due_at is not None:
                comparable_due_at = (
                    due_at.replace(tzinfo=UTC) if due_at.tzinfo is None else due_at
                )
                if comparable_due_at < now:
                    overdue_count += 1
                    workload["overdue_count"] = int(workload["overdue_count"]) + 1
        teams = sorted(workloads.values(), key=lambda item: str(item["assignee_team"]))
        return {
            "total_open": len(rows),
            "overdue_count": overdue_count,
            "teams": teams,
        }

    async def reassign_ticket(
        self,
        ticket_id: str,
        assignee_team: str,
        reviewer_id: str,
        note: str | None = None,
    ) -> dict[str, Any] | None:
        now = datetime.now(UTC)
        async with self.sessions.begin() as session:
            ticket = await session.scalar(
                select(TicketRow)
                .where(TicketRow.ticket_id == ticket_id)
                .with_for_update()
            )
            if ticket is None:
                return None
            previous_team = ticket.assignee_team
            ticket.assignee_team = assignee_team
            ticket.assigned_at = now
            ticket.updated_at = now
            await self._persist_event(
                session,
                ticket_id=ticket.ticket_id,
                event_type="ticket_reassigned",
                created_at=now,
                actor_type="reviewer",
                actor_id=reviewer_id,
                details={
                    "from_team": previous_team,
                    "assignee_team": assignee_team,
                    "note": note,
                },
                discriminator=f"{assignee_team}|{reviewer_id}|{now.isoformat()}",
            )
            await session.flush()
            return self._ticket_queue_dict(ticket)

    async def sweep_overdue_tickets(
        self, now: datetime | None = None
    ) -> dict[str, Any]:
        now = now or datetime.now(UTC)
        terminal_statuses = {"resolved", "closed"}
        escalated: list[str] = []
        async with self.sessions.begin() as session:
            rows = (
                await session.scalars(
                    select(TicketRow)
                    .where(
                        TicketRow.sla_due_at.is_not(None),
                        TicketRow.sla_due_at < now,
                        TicketRow.escalation_level == 0,
                        TicketRow.status.not_in(terminal_statuses),
                    )
                    .with_for_update()
                )
            ).all()
            for ticket in rows:
                previous_team = ticket.assignee_team
                ticket.escalation_level = 1
                ticket.assignee_team = (
                    "incident-command" if ticket.priority == "urgent" else "support-leads"
                )
                ticket.updated_at = now
                await self._persist_event(
                    session,
                    ticket_id=ticket.ticket_id,
                    event_type="sla_escalated",
                    created_at=now,
                    actor_type="system",
                    actor_id="sla-sweeper",
                    details={
                        "from_team": previous_team,
                        "assignee_team": ticket.assignee_team,
                        "sla_due_at": ticket.sla_due_at.isoformat()
                        if ticket.sla_due_at
                        else None,
                        "escalation_level": ticket.escalation_level,
                    },
                    discriminator=str(ticket.escalation_level),
                )
                escalated.append(ticket.ticket_id)
        return {"escalated_count": len(escalated), "ticket_ids": escalated}

    async def dispose(self) -> None:
        await self.engine.dispose()


@cache
def get_mysql_gateway() -> MySQLBusinessGateway:
    engine = create_async_engine(
        mysql_url(),
        pool_pre_ping=True,
        pool_recycle=1800,
        pool_size=settings.MYSQL_POOL_SIZE,
        max_overflow=settings.MYSQL_MAX_OVERFLOW,
    )
    return MySQLBusinessGateway(engine)
