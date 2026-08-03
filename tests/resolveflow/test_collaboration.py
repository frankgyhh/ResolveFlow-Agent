from datetime import UTC, datetime, timedelta

from resolveflow.collaboration import collaboration_update
from resolveflow.models import SupportTicket, TicketCategory, TicketPriority


def _ticket(**updates) -> SupportTicket:
    values = {
        "ticket_id": "ticket-collaboration",
        "thread_id": "thread-collaboration",
        "customer_id": "customer-1",
        "subject": "Test ticket",
        "description": "Test ticket description",
        "created_at": datetime(2026, 7, 31, 10, 0, tzinfo=UTC),
        "updated_at": datetime(2026, 7, 31, 10, 0, tzinfo=UTC),
    }
    return SupportTicket(**(values | updates))


def test_refund_is_assigned_to_billing_ops_with_four_hour_sla() -> None:
    ticket = _ticket()
    now = ticket.created_at + timedelta(minutes=2)

    update = collaboration_update(
        ticket, TicketCategory.REFUND, TicketPriority.NORMAL, now
    )

    assert update["assignee_team"] == "billing-ops"
    assert update["assigned_at"] == now
    assert update["sla_due_at"] == ticket.created_at + timedelta(hours=4)


def test_urgent_ticket_routes_to_incident_response_without_extending_sla() -> None:
    original_due_at = datetime(2026, 7, 31, 10, 10, tzinfo=UTC)
    assigned_at = datetime(2026, 7, 31, 10, 1, tzinfo=UTC)
    ticket = _ticket(sla_due_at=original_due_at, assigned_at=assigned_at)

    update = collaboration_update(
        ticket,
        TicketCategory.TECHNICAL,
        TicketPriority.URGENT,
        datetime(2026, 7, 31, 10, 5, tzinfo=UTC),
    )

    assert update["assignee_team"] == "incident-response"
    assert update["assigned_at"] == assigned_at
    assert update["sla_due_at"] == original_due_at
