from resolveflow.models import (
    RequestKind,
    SupportTicket,
    TicketCategory,
    TicketPriority,
    TriageDecision,
)
from resolveflow.triage import ground_triage_decision, rule_based_triage


def ticket(text: str) -> SupportTicket:
    return SupportTicket(
        ticket_id="ticket-refund-intent",
        customer_id="demo-customer",
        subject=text,
        description=text,
    )


def test_refund_process_question_is_read_only_information() -> None:
    decision = rule_based_triage(ticket("退款需要等多久，流程是什么？"))

    assert decision.category == TicketCategory.REFUND
    assert decision.request_kind == RequestKind.INFORMATION
    assert decision.needs_clarification is False
    assert decision.clarification_question is None


def test_explicit_refund_request_still_requires_order_id() -> None:
    decision = rule_based_triage(ticket("重复扣费了，请帮我退款。"))

    assert decision.category == TicketCategory.REFUND
    assert decision.request_kind == RequestKind.ACTION
    assert decision.needs_clarification is True
    assert "订单号" in str(decision.clarification_question)


def test_refund_request_without_known_order_routes_to_order_lookup() -> None:
    decision = rule_based_triage(ticket("我想退款，但我不知道订单号码。"))

    assert decision.category == TicketCategory.REFUND
    assert decision.request_kind == RequestKind.ACTION
    assert decision.needs_clarification is True
    assert decision.order_lookup_requested is True
    assert decision.clarification_question == "请选择需要退款的订单。"


def test_grounding_prevents_model_from_turning_policy_question_into_action() -> None:
    model_decision = TriageDecision(
        category=TicketCategory.REFUND,
        request_kind=RequestKind.ACTION,
        priority=TicketPriority.NORMAL,
        confidence=0.91,
        needs_clarification=True,
        clarification_question="请提供订单号",
    )

    grounded = ground_triage_decision(ticket("退款审核流程是什么，需要多长时间？"), model_decision)

    assert grounded.request_kind == RequestKind.INFORMATION
    assert grounded.needs_clarification is False
    assert grounded.clarification_question is None
