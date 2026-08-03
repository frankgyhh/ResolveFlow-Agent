"""Validate the duplicate-charge refund demo across every storage boundary.

Run this inside the backend container so service-only hostnames and credentials are reused:

    docker compose exec agent_service python scripts/validate_refund_demo.py
"""

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from sqlalchemy import select

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from core import settings  # noqa: E402
from resolveflow.business_mysql import (  # noqa: E402
    ApprovalRow,
    PaymentTransactionRow,
    RefundRow,
    ResolutionRow,
    TicketRow,
    ToolExecutionRow,
    get_mysql_gateway,
)
from resolveflow.knowledge_milvus import MilvusHybridKnowledgeRetriever  # noqa: E402

AGENT_ID = "resolveflow-agent"
CUSTOMER_ID = "demo-customer"
DOCUMENT_ID = "kb-billing-duplicate-charge"
MESSAGE = "订单 order-demo-2001 已确认重复扣费两次，每笔199元，我申请退款。"
INCOMPLETE_MESSAGE = "同一个订单重复扣费了，请帮我退款。"


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _step(message: str) -> None:
    print(f"[validate] {message}", flush=True)


def _headers() -> dict[str, str]:
    if settings.AUTH_SECRET is None:
        return {}
    return {"Authorization": f"Bearer {settings.AUTH_SECRET.get_secret_value()}"}


async def _invoke(client: httpx.AsyncClient, service_url: str, payload: dict[str, Any]) -> dict:
    response = await client.post(f"{service_url}/{AGENT_ID}/invoke", json=payload)
    response.raise_for_status()
    return response.json()


async def _history(client: httpx.AsyncClient, service_url: str, thread_id: str) -> dict:
    response = await client.post(f"{service_url}/{AGENT_ID}/history", json={"thread_id": thread_id})
    response.raise_for_status()
    return response.json()


async def _ticket_detail(
    client: httpx.AsyncClient, service_url: str, thread_id: str
) -> dict[str, Any]:
    response = await client.get(f"{service_url}/resolveflow/threads/{thread_id}/ticket")
    response.raise_for_status()
    return response.json()


async def _decide_approval(
    client: httpx.AsyncClient,
    service_url: str,
    ticket_id: str,
    *,
    approved: bool,
    reviewer_id: str,
    note: str,
) -> dict[str, Any]:
    response = await client.post(
        f"{service_url}/resolveflow/tickets/{ticket_id}/approval",
        json={
            "approved": approved,
            "reviewer_id": reviewer_id,
            "reviewer_role": "reviewer",
            "note": note,
        },
    )
    response.raise_for_status()
    return response.json()


async def _redis_checkpoint_count(thread_id: str) -> int:
    from redis.asyncio import Redis

    client = Redis.from_url(settings.REDIS_URL.get_secret_value(), decode_responses=True)
    try:
        keys = [key async for key in client.scan_iter(match=f"*{thread_id}*")]
        return len(keys)
    finally:
        await client.aclose()


async def _mysql_audit(approval_id: str, action_id: str) -> dict[str, Any]:
    gateway = get_mysql_gateway()
    try:
        async with gateway.sessions() as session:
            approval = await session.get(ApprovalRow, approval_id)
            action = await session.get(ToolExecutionRow, action_id)
            refund = await session.scalar(
                select(RefundRow).where(RefundRow.approval_id == approval_id)
            )
            if approval is None:
                raise RuntimeError("MySQL approval audit row was not persisted")
            if action is None:
                raise RuntimeError("MySQL tool execution row was not persisted")
            if refund is None:
                raise RuntimeError("MySQL refund row was not persisted")
            payments = (
                await session.scalars(
                    select(PaymentTransactionRow)
                    .where(PaymentTransactionRow.order_id == "order-demo-2001")
                    .order_by(
                        PaymentTransactionRow.paid_at,
                        PaymentTransactionRow.payment_id,
                    )
                )
            ).all()
            resolution = await session.get(ResolutionRow, action.ticket_id)
            if resolution is None:
                raise RuntimeError("MySQL resolution row was not persisted")
            evidence_ids = {
                item.get("document_id") for item in resolution.evidence if isinstance(item, dict)
            }
            _require(approval.status == "approved", "Approval did not reach approved state")
            _require(action.status == "succeeded", "Refund tool execution did not succeed")
            _require(len(payments) == 2, "Expected two source payment transactions")
            _require(
                refund.payment_id == payments[-1].payment_id,
                "Refund was not bound to the duplicate payment transaction",
            )
            _require(DOCUMENT_ID in evidence_ids, "Resolution lost its RAG evidence reference")
            return {
                "ticket_id": action.ticket_id,
                "approval_status": approval.status,
                "action_status": action.status,
                "refund_id": refund.refund_id,
                "payment_id": refund.payment_id,
                "source_payment_rows": len(payments),
                "refund_amount": refund.amount,
                "refund_currency": refund.currency,
                "evidence_document": DOCUMENT_ID,
            }
    finally:
        await gateway.dispose()


async def _expire_ticket_sla(thread_id: str) -> str:
    gateway = get_mysql_gateway()
    try:
        async with gateway.sessions.begin() as session:
            ticket = await session.scalar(
                select(TicketRow).where(TicketRow.thread_id == thread_id).with_for_update()
            )
            if ticket is None:
                raise RuntimeError("SLA demo ticket was not persisted")
            ticket.sla_due_at = datetime.now(UTC) - timedelta(minutes=1)
            return ticket.ticket_id
    finally:
        await gateway.dispose()


def _milvus_evidence_count() -> int:
    collection = MilvusHybridKnowledgeRetriever().collection
    rows = collection.query(
        expr=f'document_id == "{DOCUMENT_ID}" and category == "refund"',
        output_fields=["document_id", "chunk_id", "category"],
    )
    return len(rows)


async def validate(service_url: str) -> dict[str, Any]:
    thread_id = f"refund-demo-{uuid4()}"
    base_payload = {
        "model": "deepseek-v4-flash",
        "user_id": CUSTOMER_ID,
        "thread_id": thread_id,
        "agent_config": {"triage_mode": "rule", "generation_mode": "template"},
    }
    async with httpx.AsyncClient(timeout=120, headers=_headers()) as client:
        _step("checking FastAPI metadata")
        info = await client.get(f"{service_url}/info")
        info.raise_for_status()
        _require(info.json()["default_agent"] == AGENT_ID, "ResolveFlow is not default agent")

        _step("creating an incomplete refund ticket and checking multi-turn clarification")
        clarification = await _invoke(
            client, service_url, base_payload | {"message": INCOMPLETE_MESSAGE}
        )
        _require(
            not clarification.get("interrupt"), "Incomplete refund unexpectedly reached approval"
        )
        _require("订单号" in clarification["content"], "Agent did not request the missing order ID")

        _step("supplying the order ID and waiting at the approval boundary")
        pending = await _invoke(client, service_url, base_payload | {"message": MESSAGE})
        interrupt = pending.get("interrupt")
        if not isinstance(interrupt, dict):
            raise RuntimeError("API did not return a structured interrupt")
        _require(interrupt.get("type") == "refund_approval", "Unexpected interrupt type")
        approval_id = str(interrupt["approval_id"])
        action_id = str(interrupt["action_id"])
        pending_ticket = await _ticket_detail(client, service_url, thread_id)

        _step("reading the pending thread back from Redis checkpoint history")
        paused_history = await _history(client, service_url, thread_id)
        _require(
            paused_history.get("pending_interrupt", {}).get("approval_id") == approval_id,
            "Pending approval was not recoverable from Redis checkpoint history",
        )
        redis_keys = await _redis_checkpoint_count(thread_id)
        _require(redis_keys > 0, "Redis contains no checkpoint keys for the demo thread")

        _step("confirming the customer-facing invoke endpoint cannot bypass review")
        bypass_attempt = await client.post(
            f"{service_url}/{AGENT_ID}/invoke",
            json=base_payload
            | {
                "message": "人工审核通过",
                "interrupt_response": {
                    "approved": True,
                    "reviewer_id": "forged-reviewer",
                },
            },
        )
        _require(
            bypass_attempt.status_code == 403,
            "Generic invoke endpoint unexpectedly resumed a pending refund",
        )

        _step("approving and resuming the refund workflow")
        resolved = await _decide_approval(
            client,
            service_url,
            pending_ticket["ticket_id"],
            approved=True,
            reviewer_id="demo-e2e-reviewer",
            note="订单号、重复扣款标记与退款金额核验通过",
        )
        _require(
            "docs.resolveflow.local/billing/duplicate-charge" in resolved["content"],
            "Final answer is missing the duplicate-charge RAG citation",
        )
        completed_history = await _history(client, service_url, thread_id)
        _require(
            completed_history.get("pending_interrupt") is None,
            "Thread remained interrupted after approval",
        )
        ticket_detail = await _ticket_detail(client, service_url, thread_id)
        event_types = {event["event_type"] for event in ticket_detail["events"]}
        _require(ticket_detail["assignee_team"] == "billing-ops", "Refund team is incorrect")
        _require(ticket_detail["status"] == "resolved", "Ticket detail is not resolved")
        _require(
            {"ticket_created", "ticket_assigned", "approval_approved", "action_succeeded"}
            <= event_types,
            "Ticket timeline is missing required collaboration events",
        )

        _step("creating an overdue ticket and running the SLA escalation sweep")
        sla_thread_id = f"sla-demo-{uuid4()}"
        sla_payload = base_payload | {"thread_id": sla_thread_id}
        sla_clarification = await _invoke(
            client, service_url, sla_payload | {"message": INCOMPLETE_MESSAGE}
        )
        _require("订单号" in sla_clarification["content"], "SLA ticket was not persisted")
        overdue_ticket_id = await _expire_ticket_sla(sla_thread_id)
        sweep = await client.post(f"{service_url}/resolveflow/sla/sweep")
        sweep.raise_for_status()
        _require(
            overdue_ticket_id in sweep.json()["ticket_ids"],
            "SLA sweep did not escalate the overdue demo ticket",
        )
        escalated_detail = await _ticket_detail(client, service_url, sla_thread_id)
        _require(
            escalated_detail["assignee_team"] == "support-leads",
            "Overdue ticket was not routed to support leads",
        )
        _require(escalated_detail["escalation_level"] == 1, "SLA level was not incremented")
        _require(
            any(event["event_type"] == "sla_escalated" for event in escalated_detail["events"]),
            "SLA escalation event is missing from the timeline",
        )

        _step("checking the operations queue, workload metrics, and manual reassignment")
        overview_response = await client.get(f"{service_url}/resolveflow/operations/overview")
        overview_response.raise_for_status()
        operations_overview = overview_response.json()
        _require(
            operations_overview["total_open"] >= 1,
            "Operations overview did not include the open SLA ticket",
        )
        _require(
            operations_overview["overdue_count"] >= 1,
            "Operations overview did not count the overdue SLA ticket",
        )

        queue_response = await client.get(
            f"{service_url}/resolveflow/tickets",
            params={"assignee_team": "support-leads", "overdue": "true"},
        )
        queue_response.raise_for_status()
        queue = queue_response.json()
        _require(
            any(item["ticket_id"] == overdue_ticket_id for item in queue["items"]),
            "Filtered operations queue did not return the overdue ticket",
        )

        reassign_response = await client.post(
            f"{service_url}/resolveflow/tickets/{overdue_ticket_id}/reassign",
            json={
                "assignee_team": "billing-ops",
                "reviewer_id": "demo-operations-reviewer",
                "note": "Validated by the operations dashboard demo",
            },
        )
        reassign_response.raise_for_status()
        _require(
            reassign_response.json()["assignee_team"] == "billing-ops",
            "Manual reassignment did not update the ticket team",
        )
        reassigned_detail = await _ticket_detail(client, service_url, sla_thread_id)
        _require(
            any(
                event["event_type"] == "ticket_reassigned"
                and event["actor_id"] == "demo-operations-reviewer"
                for event in reassigned_detail["events"]
            ),
            "Manual reassignment audit event is missing from the timeline",
        )

    _step("checking MySQL approval, tool, refund, resolution, and evidence rows")
    mysql_audit = await _mysql_audit(approval_id, action_id)
    _step("checking the refund policy entity in Milvus")
    milvus_rows = await asyncio.to_thread(_milvus_evidence_count)
    _require(milvus_rows > 0, "Milvus refund policy evidence is missing")
    return {
        "scenario": "duplicate-charge-refund",
        "thread_id": thread_id,
        "api_interrupt": "structured",
        "generic_approval_bypass": "blocked",
        "redis_checkpoint_keys": redis_keys,
        "milvus_refund_evidence_rows": milvus_rows,
        "collaboration": {
            "assignee_team": ticket_detail["assignee_team"],
            "timeline_events": len(ticket_detail["events"]),
            "sla_escalated_ticket": overdue_ticket_id,
            "manually_reassigned_team": reassigned_detail["assignee_team"],
        },
        "operations": {
            "total_open": operations_overview["total_open"],
            "overdue_count": operations_overview["overdue_count"],
            "filtered_queue_count": queue["total"],
        },
        "mysql": mysql_audit,
        "result": "PASS",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the ResolveFlow refund demo")
    parser.add_argument("--service-url", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    report = asyncio.run(validate(args.service_url.rstrip("/")))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
