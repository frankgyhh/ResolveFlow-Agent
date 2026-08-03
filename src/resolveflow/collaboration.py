"""Deterministic ticket assignment and SLA policy."""

from datetime import datetime, timedelta

from resolveflow.models import SupportTicket, TicketCategory, TicketPriority

TEAM_BY_CATEGORY: dict[TicketCategory, str] = {
    TicketCategory.REFUND: "billing-ops",
    TicketCategory.ORDER: "service-desk",
    TicketCategory.BILLING: "billing-ops",
    TicketCategory.ACCOUNT: "account-support",
    TicketCategory.TECHNICAL: "technical-support",
    TicketCategory.COMPLAINT: "customer-success",
    TicketCategory.GENERAL: "service-desk",
    TicketCategory.UNKNOWN: "service-desk",
}

SLA_BY_PRIORITY: dict[TicketPriority, timedelta] = {
    TicketPriority.URGENT: timedelta(minutes=15),
    TicketPriority.HIGH: timedelta(hours=1),
    TicketPriority.NORMAL: timedelta(hours=4),
    TicketPriority.LOW: timedelta(hours=24),
}


def collaboration_update(
    ticket: SupportTicket,
    category: TicketCategory,
    priority: TicketPriority,
    now: datetime,
) -> dict[str, object]:
    """Return stable assignment fields without extending an existing SLA."""
    team = "incident-response" if priority == TicketPriority.URGENT else TEAM_BY_CATEGORY[category]
    candidate_due_at = ticket.created_at + SLA_BY_PRIORITY[priority]
    sla_due_at = (
        min(ticket.sla_due_at, candidate_due_at)
        if ticket.sla_due_at is not None
        else candidate_due_at
    )
    return {
        "assignee_team": team,
        "assigned_at": ticket.assigned_at or now,
        "sla_due_at": sla_due_at,
    }
