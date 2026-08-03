from hashlib import sha256
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from resolveflow.business import (
    BusinessToolError,
    _await_if_needed,
    execute_gateway_action,
    get_business_gateway,
)
from resolveflow.collaboration import collaboration_update
from resolveflow.dialogue import classify_conversation_turn
from resolveflow.generation import generate_dialogue_reply, generate_grounded_response
from resolveflow.knowledge import get_knowledge_retriever
from resolveflow.models import (
    ActionStatus,
    ApprovalDecision,
    ApprovalRequest,
    ApprovalStatus,
    CustomerProfile,
    EvidenceReference,
    RequestKind,
    ResolutionResult,
    ResolveFlowState,
    RiskLevel,
    SupportTicket,
    TicketCategory,
    TicketPriority,
    TicketStatus,
    ToolAction,
    TriageSource,
    TurnIntent,
    utc_now,
)
from resolveflow.triage import (
    ORDER_ID_PATTERN,
    classify_ticket,
    selected_order_candidate,
    wants_capabilities,
)

ACTION_SPECS: dict[TicketCategory, tuple[str, RiskLevel]] = {
    TicketCategory.REFUND: ("issue_refund", RiskLevel.HIGH),
    TicketCategory.ORDER: ("list_customer_orders", RiskLevel.READ_ONLY),
    TicketCategory.BILLING: ("lookup_subscription", RiskLevel.READ_ONLY),
    TicketCategory.ACCOUNT: ("lookup_account", RiskLevel.READ_ONLY),
    TicketCategory.TECHNICAL: ("inspect_service_status", RiskLevel.READ_ONLY),
    TicketCategory.COMPLAINT: ("search_support_policy", RiskLevel.READ_ONLY),
    TicketCategory.GENERAL: ("search_support_policy", RiskLevel.READ_ONLY),
    TicketCategory.UNKNOWN: ("search_support_policy", RiskLevel.READ_ONLY),
}

CAPABILITIES_REPLY = (
    "我可以帮你查询本人订单，诊断账号、账单和服务故障，检索客服政策，"
    "并提交退款申请。退款等资金操作会暂停并交由人工审核。"
)


def _checkpoint_model_value(value: object) -> object:
    """Unwrap LangChain's JSON constructor envelope used by Redis checkpoints."""
    if (
        isinstance(value, dict)
        and value.get("lc") == 2
        and value.get("type") == "constructor"
        and isinstance(value.get("kwargs"), dict)
    ):
        return value["kwargs"]
    return value


def _latest_user_text(state: ResolveFlowState) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            if not isinstance(message.content, str):
                raise ValueError("ResolveFlow currently accepts text-only tickets")
            text = message.content.strip()
            if text:
                return text
    raise ValueError("A non-empty customer message is required")


def _stable_id(prefix: str, *parts: str) -> str:
    value = "|".join(parts).encode()
    return f"{prefix}-{sha256(value).hexdigest()[:12]}"


def _new_ticket_state(text: str, config: RunnableConfig) -> dict[str, object]:
    configurable = config.get("configurable", {})
    customer_id = str(configurable.get("user_id") or "anonymous")
    thread_id = str(configurable.get("thread_id")) if configurable.get("thread_id") else None
    ticket = SupportTicket(
        ticket_id=_stable_id("ticket", customer_id, thread_id or "no-thread", text),
        thread_id=thread_id,
        customer_id=customer_id,
        subject=text[:80],
        description=text,
    )
    route = "capabilities" if wants_capabilities(text) else "triage"
    return {
        "ticket": ticket,
        "customer": CustomerProfile(customer_id=customer_id),
        "evidence": [],
        "planned_actions": [],
        "pending_approval": None,
        "approval_history": [],
        "resolution": None,
        "retry_count": 0,
        "last_error": None,
        "clarification_question": None,
        "request_kind": RequestKind.ACTION,
        "order_lookup_requested": False,
        "turn_route": route,
        "order_candidates": [],
        "turn_intent_source": TriageSource.RULE,
        "turn_intent_confidence": 1.0,
    }


async def ingest_ticket(state: ResolveFlowState, config: RunnableConfig) -> dict[str, object]:
    text = _latest_user_text(state)
    existing_value = state.get("ticket")
    if existing_value is not None:
        existing = SupportTicket.model_validate(_checkpoint_model_value(existing_value))
        if existing.status in {TicketStatus.RESOLVED, TicketStatus.CLOSED}:
            return _new_ticket_state(text, config)
        if existing.status != TicketStatus.WAITING_CUSTOMER:
            return {"turn_route": "triage"}

        explicit_order = ORDER_ID_PATTERN.search(text)
        selected_order = selected_order_candidate(text, list(state.get("order_candidates", [])))
        if explicit_order is not None or selected_order is not None:
            decision_intent = TurnIntent.CONTINUE
            decision_category = None
            decision_source = TriageSource.RULE
            decision_confidence = 1.0
            decision_error = None
        else:
            decision, decision_source, decision_error = await classify_conversation_turn(
                text, existing, config
            )
            decision_intent = decision.intent
            decision_category = decision.category
            decision_confidence = decision.confidence

        turn_metadata: dict[str, object] = {
            "turn_intent_source": decision_source,
            "turn_intent_confidence": decision_confidence,
            "last_error": decision_error,
        }
        if decision_intent == TurnIntent.CANCEL:
            return {"turn_route": "cancel", **turn_metadata}
        if decision_intent == TurnIntent.QUERY_ORDERS:
            updated_ticket = existing.model_copy(
                update={
                    "description": f"{existing.description}\n{text}",
                    "updated_at": utc_now(),
                }
            )
            return {
                "ticket": updated_ticket,
                "retry_count": state.get("retry_count", 0) + 1,
                "clarification_question": None,
                "turn_route": "list_orders",
                **turn_metadata,
            }
        if decision_intent == TurnIntent.CAPABILITIES:
            return {"turn_route": "capabilities", **turn_metadata}
        if decision_intent == TurnIntent.SWITCH and decision_category is not None:
            closed_ticket = existing.model_copy(
                update={"status": TicketStatus.CLOSED, "updated_at": utc_now()}
            )
            await _await_if_needed(get_business_gateway().persist_ticket(closed_ticket))
            new_state = _new_ticket_state(text, config)
            new_state.update(turn_metadata)
            return new_state

        normalized_text = (
            f"{text}\n订单号是 {selected_order}" if selected_order is not None else text
        )
        updated_ticket = existing.model_copy(
            update={
                "description": f"{existing.description}\n{normalized_text}",
                "status": TicketStatus.NEW,
                "updated_at": utc_now(),
            }
        )
        return {
            "ticket": updated_ticket,
            "retry_count": state.get("retry_count", 0) + 1,
            "clarification_question": None,
            "turn_route": "triage",
            **turn_metadata,
        }
    return _new_ticket_state(text, config)


def route_after_ingest(
    state: ResolveFlowState,
) -> Literal["triage", "list_orders", "cancel", "capabilities"]:
    return state.get("turn_route") or "triage"


async def list_orders_for_clarification(
    state: ResolveFlowState,
    config: RunnableConfig,
) -> dict[str, object]:
    ticket = SupportTicket.model_validate(_checkpoint_model_value(state["ticket"]))
    action = ToolAction(
        action_id=_stable_id("action", ticket.ticket_id, "list_customer_orders", "clarify"),
        tool_name="list_customer_orders",
        arguments={"ticket_id": ticket.ticket_id, "customer_id": ticket.customer_id},
        risk_level=RiskLevel.READ_ONLY,
        status=ActionStatus.PLANNED,
    )
    gateway = get_business_gateway()
    try:
        result = await execute_gateway_action(gateway, action, [])
        completed_action = action.model_copy(
            update={"status": ActionStatus.SUCCEEDED, "result": result}
        )
        orders = result.get("orders", [])
        candidates = [str(order["order_id"]) for order in orders]
        if orders:
            lines = [
                f"{index}. {order['order_id']} · {order['status']} · {order['amount']:.2f} {order['currency']}"
                for index, order in enumerate(orders, start=1)
            ]
            fallback = (
                f"我查到当前账号共有 {len(orders)} 笔订单：\n\n"
                + "\n".join(lines)
                + "\n\n请回复序号或订单号，我会继续处理退款。"
            )
        else:
            fallback = "当前账号下没有查询到订单。你可以切换账号，或取消本次退款申请。"
    except BusinessToolError as exc:
        completed_action = action.model_copy(
            update={"status": ActionStatus.FAILED, "error": str(exc)}
        )
        candidates = []
        orders = []
        fallback = "暂时无法查询订单，退款任务已保留。请稍后重试或联系人工客服。"
    reply, generation_source, generation_error = await generate_dialogue_reply(
        "present_verified_order_options_for_refund",
        {
            "active_task": "refund_request_waiting_for_order_selection",
            "orders": orders,
            "next_step": "ask the customer to choose by ordinal or exact order ID",
            "no_order_result": not bool(orders),
        },
        fallback,
        config,
        allowed_order_ids=candidates,
    )
    await _await_if_needed(gateway.persist_ticket(ticket))
    await _await_if_needed(gateway.persist_action(ticket.ticket_id, completed_action))
    return {
        "planned_actions": [completed_action],
        "order_candidates": candidates,
        "order_lookup_requested": False,
        "clarification_question": "请选择需要退款的订单",
        "turn_route": None,
        "generation_source": generation_source,
        "last_error": generation_error or state.get("last_error"),
        "messages": [AIMessage(content=reply)],
    }


async def cancel_active_ticket(
    state: ResolveFlowState, config: RunnableConfig
) -> dict[str, object]:
    ticket = SupportTicket.model_validate(_checkpoint_model_value(state["ticket"]))
    closed_ticket = ticket.model_copy(
        update={"status": TicketStatus.CLOSED, "updated_at": utc_now()}
    )
    fallback = "已取消当前退款申请，系统不会执行任何资金操作。你可以继续咨询其他问题。"
    reply, generation_source, generation_error = await generate_dialogue_reply(
        "confirm_customer_cancelled_refund",
        {
            "refund_request_cancelled": True,
            "financial_action_executed": False,
            "customer_may_start_another_support_request": True,
        },
        fallback,
        config,
        required_groups=[("取消",), ("未执行", "不会执行", "没有执行")],
    )
    resolution = ResolutionResult(
        ticket_id=ticket.ticket_id,
        summary="客户主动取消退款申请",
        customer_reply=reply,
        confidence=1.0,
        needs_human_review=False,
    )
    gateway = get_business_gateway()
    await _await_if_needed(gateway.persist_ticket(closed_ticket))
    await _await_if_needed(gateway.persist_resolution(resolution))
    return {
        "ticket": closed_ticket,
        "resolution": resolution,
        "planned_actions": [],
        "pending_approval": None,
        "order_candidates": [],
        "turn_route": None,
        "generation_source": generation_source,
        "last_error": generation_error or state.get("last_error"),
        "messages": [AIMessage(content=reply)],
    }


async def answer_capabilities(state: ResolveFlowState, config: RunnableConfig) -> dict[str, object]:
    ticket = SupportTicket.model_validate(_checkpoint_model_value(state["ticket"]))
    if ticket.status == TicketStatus.WAITING_CUSTOMER:
        fallback = (
            f"{CAPABILITIES_REPLY}\n\n当前退款任务仍在等待订单号。"
            "你可以说“查看我的订单”、直接提供订单号，或说“取消退款”。"
        )
    else:
        fallback = CAPABILITIES_REPLY
    reply, generation_source, generation_error = await generate_dialogue_reply(
        "explain_supported_customer_service_capabilities",
        {
            "supported_capabilities": [
                "query the current customer's orders",
                "diagnose account, billing, and service incidents",
                "retrieve support policy evidence",
                "submit a refund request for human approval",
            ],
            "unsupported_claims": [
                "guaranteed refund",
                "automatic compensation",
                "unverified account changes",
            ],
            "active_refund_still_waiting_for_order": (
                ticket.status == TicketStatus.WAITING_CUSTOMER
            ),
        },
        fallback,
        config,
        required_groups=[("订单",), ("退款",), ("人工", "审核")],
    )
    if ticket.status == TicketStatus.WAITING_CUSTOMER:
        return {
            "turn_route": None,
            "generation_source": generation_source,
            "last_error": generation_error or state.get("last_error"),
            "messages": [AIMessage(content=reply)],
        }

    updated_at = utc_now()
    resolved_ticket = ticket.model_copy(
        update={
            "category": TicketCategory.GENERAL,
            "status": TicketStatus.RESOLVED,
            "updated_at": updated_at,
            **collaboration_update(
                ticket, TicketCategory.GENERAL, TicketPriority.NORMAL, updated_at
            ),
        }
    )
    resolution = ResolutionResult(
        ticket_id=ticket.ticket_id,
        summary="已说明客服 Agent 能力范围",
        customer_reply=reply,
        confidence=1.0,
        needs_human_review=False,
    )
    gateway = get_business_gateway()
    await _await_if_needed(gateway.persist_ticket(resolved_ticket))
    await _await_if_needed(gateway.persist_resolution(resolution))
    return {
        "ticket": resolved_ticket,
        "resolution": resolution,
        "turn_route": None,
        "generation_source": generation_source,
        "last_error": generation_error or state.get("last_error"),
        "messages": [AIMessage(content=reply)],
    }


async def triage_ticket(state: ResolveFlowState, config: RunnableConfig) -> dict[str, object]:
    ticket = state["ticket"]
    decision, source, error = await classify_ticket(ticket, config)
    status = TicketStatus.WAITING_CUSTOMER if decision.needs_clarification else TicketStatus.TRIAGED
    updated_at = utc_now()
    updated_ticket = ticket.model_copy(
        update={
            "category": decision.category,
            "priority": decision.priority,
            "product": decision.product or ticket.product,
            "order_id": decision.order_id or ticket.order_id,
            "error_codes": decision.error_codes,
            "status": status,
            "updated_at": updated_at,
            **collaboration_update(ticket, decision.category, decision.priority, updated_at),
        }
    )
    result: dict[str, object] = {
        "ticket": updated_ticket,
        "triage_source": source,
        "triage_confidence": decision.confidence,
        "request_kind": decision.request_kind,
        "order_lookup_requested": decision.order_lookup_requested,
        "clarification_question": decision.clarification_question,
        "last_error": error,
        "turn_route": None,
        "order_candidates": []
        if not decision.needs_clarification
        else state.get("order_candidates", []),
    }
    await _await_if_needed(get_business_gateway().persist_ticket(updated_ticket))
    return result


def route_after_triage(
    state: ResolveFlowState,
) -> Literal["list_orders", "clarify", "plan"]:
    if state.get("order_lookup_requested"):
        return "list_orders"
    return "clarify" if state["ticket"].status == TicketStatus.WAITING_CUSTOMER else "plan"


async def request_clarification(
    state: ResolveFlowState, config: RunnableConfig
) -> dict[str, object]:
    fallback = state.get("clarification_question") or "请补充问题发生的具体场景。"
    ticket = SupportTicket.model_validate(_checkpoint_model_value(state["ticket"]))
    reply, generation_source, generation_error = await generate_dialogue_reply(
        "ask_for_missing_information",
        {
            "active_category": ticket.category.value,
            "missing_field": "order_id" if ticket.category == TicketCategory.REFUND else "details",
            "may_offer_order_lookup": ticket.category == TicketCategory.REFUND,
            "must_not_guess_missing_values": True,
        },
        fallback,
        config,
        required_groups=[("订单",)] if ticket.category == TicketCategory.REFUND else [],
    )
    return {
        "generation_source": generation_source,
        "last_error": generation_error or state.get("last_error"),
        "messages": [AIMessage(content=reply)],
    }


def retrieve_knowledge(state: ResolveFlowState) -> dict[str, object]:
    ticket = state["ticket"]
    query = f"{ticket.subject} {ticket.description} {' '.join(ticket.error_codes)}"
    evidence = get_knowledge_retriever().retrieve(query, ticket.category, top_k=3)
    return {"evidence": evidence}


def plan_action(state: ResolveFlowState) -> dict[str, object]:
    ticket = state["ticket"]
    request_kind = state.get("request_kind", RequestKind.ACTION)
    if ticket.category == TicketCategory.REFUND and request_kind == RequestKind.INFORMATION:
        tool_name, risk_level = "search_support_policy", RiskLevel.READ_ONLY
    else:
        tool_name, risk_level = ACTION_SPECS[ticket.category]
    requires_approval = risk_level == RiskLevel.HIGH
    status = ActionStatus.WAITING_APPROVAL if requires_approval else ActionStatus.PLANNED
    arguments = {"ticket_id": ticket.ticket_id, "customer_id": ticket.customer_id}
    if ticket.category == TicketCategory.REFUND and request_kind == RequestKind.ACTION:
        if not ticket.order_id:
            raise ValueError("Refund action requires an order_id")
        arguments["order_id"] = ticket.order_id
    action = ToolAction(
        action_id=_stable_id("action", ticket.ticket_id, tool_name, ticket.order_id or ""),
        tool_name=tool_name,
        arguments=arguments,
        risk_level=risk_level,
        requires_approval=requires_approval,
        status=status,
    )
    return {"planned_actions": [action]}


def route_action(state: ResolveFlowState) -> Literal["approval", "execute"]:
    action = state["planned_actions"][-1]
    return "approval" if action.requires_approval else "execute"


def request_approval(state: ResolveFlowState) -> dict[str, object]:
    ticket = state["ticket"]
    action = state["planned_actions"][-1]
    approval = ApprovalRequest(
        approval_id=_stable_id("approval", action.action_id),
        action_id=action.action_id,
        reason=f"{action.tool_name} 属于高风险业务操作，需要人工审批。",
    )
    updated_ticket = ticket.model_copy(
        update={"status": TicketStatus.WAITING_APPROVAL, "updated_at": utc_now()}
    )
    message = AIMessage(content="该请求涉及退款操作，已生成审批任务。人工确认前系统不会执行退款。")
    return {"ticket": updated_ticket, "pending_approval": approval, "messages": [message]}


async def persist_pending_approval(state: ResolveFlowState) -> dict[str, object]:
    gateway = get_business_gateway()
    await _await_if_needed(gateway.persist_ticket(state["ticket"]))
    approval = state.get("pending_approval")
    if approval is not None:
        await _await_if_needed(gateway.persist_approval(state["ticket"].ticket_id, approval))
    return {}


def human_approval(state: ResolveFlowState) -> dict[str, object]:
    approval_value = state["pending_approval"]
    if approval_value is None:
        raise ValueError("No pending approval is available")
    approval = ApprovalRequest.model_validate(_checkpoint_model_value(approval_value))
    action = ToolAction.model_validate(_checkpoint_model_value(state["planned_actions"][-1]))
    ticket = SupportTicket.model_validate(_checkpoint_model_value(state["ticket"]))
    evidence = [
        EvidenceReference.model_validate(_checkpoint_model_value(item))
        for item in state.get("evidence", [])
    ]
    payload = interrupt(
        {
            "type": "refund_approval",
            "approval_id": approval.approval_id,
            "action_id": action.action_id,
            "reason": approval.reason,
            "tool_name": action.tool_name,
            "arguments": action.arguments,
        }
    )
    decision = ApprovalDecision.model_validate(payload)
    approval_status = ApprovalStatus.APPROVED if decision.approved else ApprovalStatus.REJECTED
    action_status = ActionStatus.APPROVED if decision.approved else ActionStatus.REJECTED
    decided_approval = approval.model_copy(
        update={
            "status": approval_status,
            "reviewer_id": decision.reviewer_id,
            "decided_at": utc_now(),
            "note": decision.note,
        }
    )
    decided_action = action.model_copy(
        update={
            "status": action_status,
            "arguments": action.arguments | {"approval_id": approval.approval_id},
        }
    )
    ticket_status = TicketStatus.IN_PROGRESS if decision.approved else TicketStatus.CLOSED
    ticket = ticket.model_copy(update={"status": ticket_status, "updated_at": utc_now()})
    return {
        "ticket": ticket,
        "planned_actions": [decided_action],
        "pending_approval": None,
        "approval_history": [decided_approval],
        "evidence": evidence,
    }


def route_after_approval(state: ResolveFlowState) -> Literal["execute", "rejected"]:
    action = state["planned_actions"][-1]
    return "execute" if action.status == ActionStatus.APPROVED else "rejected"


async def execute_action(state: ResolveFlowState) -> dict[str, object]:
    action = state["planned_actions"][-1]
    gateway = get_business_gateway()
    try:
        result = await execute_gateway_action(gateway, action, state.get("evidence", []))
        result["ticket_id"] = state["ticket"].ticket_id
        completed_action = action.model_copy(
            update={"status": ActionStatus.SUCCEEDED, "result": result}
        )
    except BusinessToolError as exc:
        completed_action = action.model_copy(
            update={"status": ActionStatus.FAILED, "error": str(exc)}
        )
    ticket = state["ticket"].model_copy(
        update={"status": TicketStatus.IN_PROGRESS, "updated_at": utc_now()}
    )
    await _await_if_needed(gateway.persist_ticket(ticket))
    await _await_if_needed(gateway.persist_action(ticket.ticket_id, completed_action))
    for approval in state.get("approval_history", []):
        await _await_if_needed(gateway.persist_approval(ticket.ticket_id, approval))
    return {"ticket": ticket, "planned_actions": [completed_action]}


async def resolve_refund_information(
    state: ResolveFlowState, config: RunnableConfig
) -> dict[str, object]:
    """Answer refund policy questions without creating a financial action."""
    ticket = state["ticket"]
    action = state["planned_actions"][-1]
    evidence = state.get("evidence", [])
    policy = next(
        (item for item in evidence if item.document_id == "kb-refund-review-process"),
        evidence[0] if evidence else None,
    )
    fallback = (
        "退款申请提交后，后台审核人员会核对订单归属、支付流水、退款原因和金额；"
        "审核通过后系统才会执行退款，人工确认前不会发生资金操作。"
        "申请进入审核队列后可以在工单中查看状态。"
        "处理时长受材料完整性和支付渠道影响，目前无法承诺固定完成时间；"
        "信息完整的申请会按队列尽快处理。"
        "如果你准备申请退款，我可以继续帮你查询或确认订单。"
    )
    verified_facts: dict[str, object] = {
        "request_type": "refund_process_and_timing_information",
        "workflow": {
            "requires_human_review": True,
            "checks": ["order ownership", "payment records", "refund reason", "amount"],
            "funds_execute_only_after_approval": True,
            "status_visible_in_ticket": True,
        },
        "timing_boundary": (
            "No fixed completion time is promised; timing depends on complete materials "
            "and the payment channel, and complete requests are handled in queue order."
        ),
        "policy_evidence": policy.model_dump(mode="json") if policy else None,
        "next_step": "Offer to query or confirm the order only if the customer wants to apply.",
    }
    reply, generation_source, generation_error = await generate_dialogue_reply(
        "answer_refund_process_and_timing_question",
        verified_facts,
        fallback,
        config,
        required_groups=[
            ("人工", "审核"),
            ("订单", "支付"),
            ("无法", "不能", "不承诺", "受"),
            ("工单", "状态"),
        ],
    )
    cited_evidence = [policy] if policy is not None else []
    if policy is not None and policy.url:
        reply = f"{reply}\n\n参考依据：[《{policy.title}》]({policy.url})"
    resolution = ResolutionResult(
        ticket_id=ticket.ticket_id,
        summary="已说明退款申请、人工审核和处理时间边界",
        customer_reply=reply,
        recommended_actions=["如需发起退款，可继续查询或提供本人订单号"],
        evidence=cited_evidence,
        confidence=min(0.95, 0.75 + (policy.score * 0.2 if policy else 0.0)),
        needs_human_review=policy is None,
    )
    resolved_ticket = ticket.model_copy(
        update={"status": TicketStatus.RESOLVED, "updated_at": utc_now()}
    )
    gateway = get_business_gateway()
    await _await_if_needed(gateway.persist_ticket(resolved_ticket))
    await _await_if_needed(gateway.persist_resolution(resolution))
    return {
        "ticket": resolved_ticket,
        "resolution": resolution,
        "pending_approval": None,
        "messages": [AIMessage(content=reply)],
        "generation_source": generation_source,
        "last_error": generation_error or state.get("last_error"),
        "planned_actions": [action],
    }


async def resolve_ticket(state: ResolveFlowState, config: RunnableConfig) -> dict[str, object]:
    if (
        state["ticket"].category == TicketCategory.REFUND
        and state.get("request_kind") == RequestKind.INFORMATION
        and state["planned_actions"][-1].tool_name == "search_support_policy"
    ):
        return await resolve_refund_information(state, config)
    ticket = state["ticket"]
    action = state["planned_actions"][-1]
    evidence = state.get("evidence", [])
    grounded, generation_source, generation_error = await generate_grounded_response(
        ticket, action, evidence, config
    )
    evidence_by_chunk = {item.chunk_id: item for item in evidence}
    cited_evidence = [
        evidence_by_chunk[chunk_id]
        for chunk_id in grounded.cited_chunk_ids
        if chunk_id in evidence_by_chunk
    ]
    citation_lines = [f"[《{item.title}》]({item.url})" for item in cited_evidence]
    customer_reply = grounded.customer_reply
    if citation_lines:
        customer_reply = f"{customer_reply}\n\n参考依据：{'；'.join(citation_lines)}"
    resolution = ResolutionResult(
        ticket_id=ticket.ticket_id,
        summary=grounded.summary,
        customer_reply=customer_reply,
        recommended_actions=grounded.recommended_actions,
        evidence=cited_evidence,
        confidence=grounded.confidence,
        needs_human_review=(
            action.status == ActionStatus.FAILED
            or (not evidence and action.tool_name == "search_support_policy")
        ),
    )
    resolved_ticket = ticket.model_copy(
        update={"status": TicketStatus.RESOLVED, "updated_at": utc_now()}
    )
    gateway = get_business_gateway()
    await _await_if_needed(gateway.persist_ticket(resolved_ticket))
    await _await_if_needed(gateway.persist_resolution(resolution))
    return {
        "ticket": resolved_ticket,
        "resolution": resolution,
        "pending_approval": None,
        "messages": [AIMessage(content=customer_reply)],
        "generation_source": generation_source,
        "last_error": generation_error or state.get("last_error"),
    }


async def resolve_rejection(state: ResolveFlowState) -> dict[str, object]:
    ticket = state["ticket"]
    customer_reply = "退款申请未通过人工审批，系统没有执行任何资金操作。"
    resolution = ResolutionResult(
        ticket_id=ticket.ticket_id,
        summary="退款操作被人工拒绝",
        customer_reply=customer_reply,
        recommended_actions=["如有新证据，请补充订单和支付流水后重新提交审核"],
        evidence=state.get("evidence", [])[:1],
        confidence=1.0,
        needs_human_review=False,
    )
    gateway = get_business_gateway()
    await _await_if_needed(gateway.persist_ticket(ticket))
    await _await_if_needed(gateway.persist_resolution(resolution))
    for approval in state.get("approval_history", []):
        await _await_if_needed(gateway.persist_approval(ticket.ticket_id, approval))
    return {"resolution": resolution, "messages": [AIMessage(content=customer_reply)]}


workflow = StateGraph(ResolveFlowState)
workflow.add_node("ingest_ticket", ingest_ticket)
workflow.add_node("list_orders_for_clarification", list_orders_for_clarification)
workflow.add_node("cancel_active_ticket", cancel_active_ticket)
workflow.add_node("answer_capabilities", answer_capabilities)
workflow.add_node("triage_ticket", triage_ticket)
workflow.add_node("request_clarification", request_clarification)
workflow.add_node("retrieve_knowledge", retrieve_knowledge)
workflow.add_node("plan_action", plan_action)
workflow.add_node("request_approval", request_approval)
workflow.add_node("persist_pending_approval", persist_pending_approval)
workflow.add_node("human_approval", human_approval)
workflow.add_node("execute_action", execute_action)
workflow.add_node("resolve_ticket", resolve_ticket)
workflow.add_node("resolve_rejection", resolve_rejection)
workflow.add_edge(START, "ingest_ticket")
workflow.add_conditional_edges(
    "ingest_ticket",
    route_after_ingest,
    {
        "triage": "triage_ticket",
        "list_orders": "list_orders_for_clarification",
        "cancel": "cancel_active_ticket",
        "capabilities": "answer_capabilities",
    },
)
workflow.add_edge("list_orders_for_clarification", END)
workflow.add_edge("cancel_active_ticket", END)
workflow.add_edge("answer_capabilities", END)
workflow.add_conditional_edges(
    "triage_ticket",
    route_after_triage,
    {
        "list_orders": "list_orders_for_clarification",
        "clarify": "request_clarification",
        "plan": "retrieve_knowledge",
    },
)
workflow.add_edge("request_clarification", END)
workflow.add_edge("retrieve_knowledge", "plan_action")
workflow.add_conditional_edges(
    "plan_action",
    route_action,
    {"approval": "request_approval", "execute": "execute_action"},
)
workflow.add_edge("request_approval", "persist_pending_approval")
workflow.add_edge("persist_pending_approval", "human_approval")
workflow.add_conditional_edges(
    "human_approval",
    route_after_approval,
    {"execute": "execute_action", "rejected": "resolve_rejection"},
)
workflow.add_edge("resolve_rejection", END)
workflow.add_edge("execute_action", "resolve_ticket")
workflow.add_edge("resolve_ticket", END)

resolveflow_agent = workflow.compile()
resolveflow_agent.name = "resolveflow-agent"
