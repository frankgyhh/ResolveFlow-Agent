from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from resolveflow import (
    ActionStatus,
    ApprovalRequest,
    ApprovalStatus,
    EvidenceReference,
    RiskLevel,
    SupportTicket,
    TicketCategory,
    TicketPriority,
    ToolAction,
    TriageDecision,
)


def test_support_ticket_rejects_invalid_timestamp_order() -> None:
    created_at = datetime.now(UTC)

    with pytest.raises(ValidationError, match="updated_at cannot be earlier"):
        SupportTicket(
            ticket_id="ticket-1",
            customer_id="customer-1",
            subject="无法登录",
            description="重置密码后仍然无法登录",
            created_at=created_at,
            updated_at=created_at - timedelta(minutes=1),
        )


def test_high_risk_action_requires_approval() -> None:
    with pytest.raises(ValidationError, match="high-risk actions must require approval"):
        ToolAction(
            action_id="action-1",
            tool_name="issue_refund",
            risk_level=RiskLevel.HIGH,
        )


def test_succeeded_action_requires_result() -> None:
    with pytest.raises(ValidationError, match="succeeded actions must include a result"):
        ToolAction(
            action_id="action-1",
            tool_name="lookup_order",
            status=ActionStatus.SUCCEEDED,
        )


def test_decided_approval_requires_reviewer_and_timestamp() -> None:
    with pytest.raises(ValidationError, match="decided approvals require"):
        ApprovalRequest(
            approval_id="approval-1",
            action_id="action-1",
            reason="退款操作需要人工确认",
            status=ApprovalStatus.APPROVED,
        )


def test_valid_approval_and_evidence_are_serializable() -> None:
    requested_at = datetime.now(UTC)
    approval = ApprovalRequest(
        approval_id="approval-1",
        action_id="action-1",
        reason="退款操作需要人工确认",
        status=ApprovalStatus.APPROVED,
        requested_at=requested_at,
        reviewer_id="agent-7",
        decided_at=requested_at + timedelta(seconds=10),
    )
    evidence = EvidenceReference(
        document_id="refund-policy",
        chunk_id="refund-policy-3",
        title="退款政策",
        excerpt="购买后七日内且未使用的订阅可以申请退款。",
        score=0.92,
        url="https://support.example.com/refunds",
    )

    assert approval.model_dump(mode="json")["status"] == "approved"
    assert evidence.model_dump(mode="json")["url"] == "https://support.example.com/refunds"


def test_triage_decision_requires_clarification_question() -> None:
    with pytest.raises(ValidationError, match="clarification_question is required"):
        TriageDecision(
            category=TicketCategory.GENERAL,
            priority=TicketPriority.NORMAL,
            confidence=0.4,
            needs_clarification=True,
        )
