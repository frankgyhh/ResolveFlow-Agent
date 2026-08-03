import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import SecretStr

from resolveflow import (
    ActionStatus,
    RequestKind,
    TicketCategory,
    TicketPriority,
    TicketStatus,
    TriageDecision,
    TriageSource,
    TurnDecision,
    TurnIntent,
)
from resolveflow.workflow import resolveflow_agent, workflow
from schema.models import DeepseekModelName


async def invoke(message: str, configurable: dict | None = None):
    config = {"user_id": "customer-1"} | (configurable or {})
    return await resolveflow_agent.ainvoke(
        {"messages": [HumanMessage(content=message)]},
        {"configurable": config},
    )


@pytest.mark.asyncio
async def test_billing_ticket_completes_safe_action() -> None:
    result = await invoke("我的专业版订单已经扣款，但账号仍然显示免费版。")

    assert result["ticket"].category == TicketCategory.BILLING
    assert result["ticket"].assignee_team == "billing-ops"
    assert result["ticket"].sla_due_at > result["ticket"].created_at
    assert result["ticket"].status == TicketStatus.RESOLVED
    assert result["planned_actions"][0].tool_name == "lookup_subscription"
    assert result["planned_actions"][0].status == ActionStatus.SUCCEEDED
    assert result["planned_actions"][0].result["entitlement_status"] == "pending_sync"
    assert result["planned_actions"][0].result["orders"][0]["status"] == "paid"
    assert result["resolution"].ticket_id == result["ticket"].ticket_id
    assert result["resolution"].evidence
    assert result["resolution"].evidence[0].document_id == "kb-billing-subscription-sync"
    assert "docs.resolveflow.local" in result["resolution"].customer_reply
    assert isinstance(result["messages"][-1], AIMessage)


@pytest.mark.asyncio
async def test_customer_can_query_order_list_without_refund_routing() -> None:
    result = await invoke(
        "我有哪些订单？",
        {
            "user_id": "demo-customer",
            "triage_mode": "rule",
            "generation_mode": "template",
        },
    )

    assert result["ticket"].category == TicketCategory.ORDER
    assert result["planned_actions"][0].tool_name == "list_customer_orders"
    assert result["planned_actions"][0].status == ActionStatus.SUCCEEDED
    assert result["planned_actions"][0].result["count"] == 3
    assert "order-demo-2001" in result["resolution"].customer_reply
    assert "请提供需要退款的订单号" not in result["resolution"].customer_reply


@pytest.mark.asyncio
async def test_refund_ticket_stops_at_approval_boundary() -> None:
    result = await invoke("订单 order-demo-1001 重复扣费了，请立即给我退款。")

    assert result["ticket"].category == TicketCategory.REFUND
    assert result["ticket"].status == TicketStatus.WAITING_APPROVAL
    assert result["planned_actions"][0].status == ActionStatus.WAITING_APPROVAL
    assert result["pending_approval"].action_id == result["planned_actions"][0].action_id
    assert result["planned_actions"][0].arguments["order_id"] == "order-demo-1001"
    assert result.get("resolution") is None
    assert result["__interrupt__"]


@pytest.mark.asyncio
async def test_refund_process_question_answers_policy_without_requesting_order() -> None:
    result = await invoke(
        "退款需要等多久，流程是什么？",
        {
            "thread_id": "refund-process-question",
            "user_id": "demo-customer",
            "triage_mode": "rule",
            "generation_mode": "template",
        },
    )

    assert result["ticket"].category == TicketCategory.REFUND
    assert result["request_kind"] == RequestKind.INFORMATION
    assert result["ticket"].status == TicketStatus.RESOLVED
    assert result["planned_actions"][0].tool_name == "search_support_policy"
    assert result["planned_actions"][0].risk_level == "read_only"
    assert result.get("pending_approval") is None
    assert not result.get("__interrupt__")
    assert "人工" in result["messages"][-1].content
    assert "固定完成时间" in result["messages"][-1].content
    assert "如果你准备申请退款" in result["messages"][-1].content
    assert "请提供需要退款的订单号" not in result["messages"][-1].content


@pytest.mark.asyncio
async def test_outage_ticket_is_marked_urgent() -> None:
    result = await invoke("生产服务宕机，所有用户都无法使用。")

    assert result["ticket"].category == TicketCategory.TECHNICAL
    assert result["ticket"].priority == TicketPriority.URGENT
    assert result["ticket"].assignee_team == "incident-response"
    assert result["ticket"].status == TicketStatus.RESOLVED


@pytest.mark.asyncio
async def test_rule_triage_extracts_explicit_error_codes() -> None:
    result = await invoke("账号访问项目时提示 auth-403 权限错误。")

    assert result["ticket"].category == TicketCategory.ACCOUNT
    assert result["ticket"].error_codes == ["AUTH-403"]


@pytest.mark.asyncio
async def test_ticket_and_action_ids_are_stable_for_retries() -> None:
    first = await invoke("登录时一直提示账号错误。")
    second = await invoke("登录时一直提示账号错误。")

    assert first["ticket"].ticket_id == second["ticket"].ticket_id
    assert first["planned_actions"][0].action_id == second["planned_actions"][0].action_id


@pytest.mark.asyncio
async def test_ticket_ids_are_isolated_between_threads() -> None:
    message = "账号登录时一直提示账号错误。"
    first = await invoke(message, {"thread_id": "thread-a"})
    second = await invoke(message, {"thread_id": "thread-b"})

    assert first["ticket"].ticket_id != second["ticket"].ticket_id


@pytest.mark.asyncio
async def test_deepseek_triage_updates_structured_ticket(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_deepseek_triage(*_args):
        return TriageDecision(
            category=TicketCategory.ACCOUNT,
            priority=TicketPriority.HIGH,
            confidence=0.94,
            product="ResolveFlow Cloud",
            error_codes=["AUTH-403"],
        )

    monkeypatch.setattr("resolveflow.triage.settings.DEEPSEEK_API_KEY", SecretStr("test-key"))
    monkeypatch.setattr("resolveflow.triage.triage_with_deepseek", fake_deepseek_triage)

    result = await invoke(
        "权限异常，请帮我检查。",
        {
            "triage_mode": "deepseek",
            "model": DeepseekModelName.DEEPSEEK_V4_FLASH,
        },
    )

    assert result["triage_source"] == TriageSource.DEEPSEEK
    assert result["triage_confidence"] == 0.94
    assert result["ticket"].category == TicketCategory.ACCOUNT
    assert result["ticket"].product == "ResolveFlow Cloud"
    assert result["ticket"].error_codes == ["AUTH-403"]


@pytest.mark.asyncio
async def test_approved_refund_resumes_and_executes() -> None:
    graph = workflow.compile(checkpointer=InMemorySaver())
    config = {
        "configurable": {
            "thread_id": "refund-approved",
            "user_id": "demo-customer",
        }
    }
    first = await graph.ainvoke(
        {"messages": [HumanMessage(content="订单 order-demo-2001 重复扣费了，请退款。")]},
        config,
    )

    assert first["__interrupt__"]
    result = await graph.ainvoke(
        Command(
            resume={
                "approved": True,
                "reviewer_id": "reviewer-1",
                "note": "订单与支付流水核验通过",
            }
        ),
        config,
    )

    assert result["approval_history"][-1].status == "approved"
    assert result["planned_actions"][0].status == ActionStatus.SUCCEEDED
    assert result["planned_actions"][0].result["status"] == "approved_for_processing"
    assert result["planned_actions"][0].result["payment_id"] == "payment-demo-2001-b"
    assert result["ticket"].status == TicketStatus.RESOLVED


@pytest.mark.asyncio
async def test_refund_collects_missing_order_id_across_turns() -> None:
    graph = workflow.compile(checkpointer=InMemorySaver())
    config = {
        "configurable": {
            "thread_id": "refund-clarification",
            "user_id": "demo-customer",
            "triage_mode": "rule",
        }
    }

    first = await graph.ainvoke(
        {"messages": [HumanMessage(content="重复扣费了，请帮我退款。")]}, config
    )

    assert first["ticket"].status == TicketStatus.WAITING_CUSTOMER
    assert first["ticket"].order_id is None
    assert "订单号" in first["messages"][-1].content
    assert not first.get("__interrupt__")

    second = await graph.ainvoke(
        {"messages": [HumanMessage(content="订单号是 order-demo-2001")]}, config
    )

    assert second["ticket"].ticket_id == first["ticket"].ticket_id
    assert second["ticket"].thread_id == "refund-clarification"
    assert second["ticket"].order_id == "order-demo-2001"
    assert second["ticket"].status == TicketStatus.WAITING_APPROVAL
    assert second["retry_count"] == 1
    assert second["__interrupt__"]


@pytest.mark.asyncio
async def test_refund_can_list_orders_and_resume_from_ordinal_selection() -> None:
    graph = workflow.compile(checkpointer=InMemorySaver())
    config = {
        "configurable": {
            "thread_id": "refund-order-selection",
            "user_id": "demo-customer",
            "triage_mode": "rule",
            "generation_mode": "template",
        }
    }

    first = await graph.ainvoke({"messages": [HumanMessage(content="我想退款。")]}, config)
    listed = await graph.ainvoke(
        {"messages": [HumanMessage(content="我不知道我的订单号，查看我的订单号。")]},
        config,
    )

    assert listed["ticket"].ticket_id == first["ticket"].ticket_id
    assert listed["ticket"].status == TicketStatus.WAITING_CUSTOMER
    assert listed["planned_actions"][0].tool_name == "list_customer_orders"
    assert listed["planned_actions"][0].status == ActionStatus.SUCCEEDED
    assert listed["order_candidates"] == [
        "order-demo-2003",
        "order-demo-2002",
        "order-demo-2001",
    ]
    assert "请回复序号或订单号" in listed["messages"][-1].content

    selected = await graph.ainvoke({"messages": [HumanMessage(content="第3个")]}, config)

    assert selected["ticket"].ticket_id == first["ticket"].ticket_id
    assert selected["ticket"].order_id == "order-demo-2001"
    assert selected["ticket"].status == TicketStatus.WAITING_APPROVAL
    assert selected["order_candidates"] == []
    assert selected["__interrupt__"]


@pytest.mark.asyncio
async def test_composite_refund_request_lists_orders_on_first_turn() -> None:
    graph = workflow.compile(checkpointer=InMemorySaver())
    config = {
        "configurable": {
            "thread_id": "refund-composite-order-lookup",
            "user_id": "demo-customer",
            "triage_mode": "rule",
            "generation_mode": "template",
        }
    }

    listed = await graph.ainvoke(
        {"messages": [HumanMessage(content="我想退款，但我不知道订单号码。")]},
        config,
    )

    assert listed["ticket"].category == TicketCategory.REFUND
    assert listed["ticket"].status == TicketStatus.WAITING_CUSTOMER
    assert listed["planned_actions"][0].tool_name == "list_customer_orders"
    assert listed["planned_actions"][0].status == ActionStatus.SUCCEEDED
    assert listed["order_candidates"] == [
        "order-demo-2003",
        "order-demo-2002",
        "order-demo-2001",
    ]
    assert "order-demo-2001" in listed["messages"][-1].content
    assert "请回复序号或订单号" in listed["messages"][-1].content
    assert "我还需要对应的订单号" not in listed["messages"][-1].content

    selected = await graph.ainvoke(
        {"messages": [HumanMessage(content="第3个")]},
        config,
    )

    assert selected["ticket"].order_id == "order-demo-2001"
    assert selected["ticket"].status == TicketStatus.WAITING_APPROVAL
    assert selected["__interrupt__"]


@pytest.mark.asyncio
async def test_waiting_refund_uses_current_turn_deepseek_router(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_turn_router(*_args):
        return (
            TurnDecision(
                intent=TurnIntent.QUERY_ORDERS,
                confidence=0.96,
                reasoning="客户不知道订单号，希望系统查询本人订单",
            ),
            TriageSource.DEEPSEEK,
            None,
        )

    monkeypatch.setattr("resolveflow.workflow.classify_conversation_turn", fake_turn_router)
    graph = workflow.compile(checkpointer=InMemorySaver())
    config = {
        "configurable": {
            "thread_id": "refund-deepseek-turn-router",
            "user_id": "demo-customer",
            "triage_mode": "rule",
            "generation_mode": "template",
        }
    }
    first = await graph.ainvoke({"messages": [HumanMessage(content="我想退款。")]}, config)
    listed = await graph.ainvoke(
        {"messages": [HumanMessage(content="这个编号我确实记不起来了，你帮我看看吧")]},
        config,
    )

    assert listed["ticket"].ticket_id == first["ticket"].ticket_id
    assert listed["turn_intent_source"] == TriageSource.DEEPSEEK
    assert listed["turn_intent_confidence"] == 0.96
    assert listed["planned_actions"][0].tool_name == "list_customer_orders"
    assert "order-demo-2001" in listed["messages"][-1].content


@pytest.mark.asyncio
async def test_customer_can_cancel_refund_during_clarification() -> None:
    graph = workflow.compile(checkpointer=InMemorySaver())
    config = {
        "configurable": {
            "thread_id": "refund-cancel",
            "user_id": "demo-customer",
            "triage_mode": "rule",
        }
    }
    await graph.ainvoke({"messages": [HumanMessage(content="我想退款。")]}, config)

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="我不想退款了，取消申请。")]}, config
    )

    assert result["ticket"].status == TicketStatus.CLOSED
    assert result["pending_approval"] is None
    assert "已取消" in result["messages"][-1].content
    assert "不会执行" in result["messages"][-1].content


@pytest.mark.asyncio
async def test_customer_can_switch_intent_during_refund_clarification() -> None:
    graph = workflow.compile(checkpointer=InMemorySaver())
    config = {
        "configurable": {
            "thread_id": "refund-switch-intent",
            "user_id": "demo-customer",
            "triage_mode": "rule",
            "generation_mode": "template",
        }
    }
    first = await graph.ainvoke({"messages": [HumanMessage(content="我想退款。")]}, config)

    switched = await graph.ainvoke(
        {"messages": [HumanMessage(content="我的账号登录提示 AUTH-403。")]}, config
    )

    assert switched["ticket"].ticket_id != first["ticket"].ticket_id
    assert switched["ticket"].category == TicketCategory.ACCOUNT
    assert switched["ticket"].status == TicketStatus.RESOLVED
    assert switched["planned_actions"][0].tool_name == "lookup_account"


@pytest.mark.asyncio
async def test_resolved_thread_accepts_a_new_customer_intent() -> None:
    graph = workflow.compile(checkpointer=InMemorySaver())
    config = {
        "configurable": {
            "thread_id": "multiple-customer-tasks",
            "user_id": "demo-customer",
            "triage_mode": "rule",
            "generation_mode": "template",
        }
    }
    first = await graph.ainvoke({"messages": [HumanMessage(content="我有哪些订单？")]}, config)
    second = await graph.ainvoke(
        {"messages": [HumanMessage(content="我的账号登录失败了。")]}, config
    )

    assert first["ticket"].category == TicketCategory.ORDER
    assert second["ticket"].ticket_id != first["ticket"].ticket_id
    assert second["ticket"].category == TicketCategory.ACCOUNT
    assert second["planned_actions"][0].tool_name == "lookup_account"


@pytest.mark.asyncio
async def test_capability_question_gets_a_conversational_answer() -> None:
    result = await invoke(
        "你好，你能做什么？",
        {
            "thread_id": "capability-question",
            "user_id": "demo-customer",
            "triage_mode": "rule",
            "generation_mode": "template",
        },
    )

    assert result["ticket"].category == TicketCategory.GENERAL
    assert result["ticket"].status == TicketStatus.RESOLVED
    assert result["planned_actions"] == []
    assert "查询本人订单" in result["messages"][-1].content
    assert "人工审核" in result["messages"][-1].content


@pytest.mark.asyncio
async def test_open_support_question_uses_grounded_knowledge() -> None:
    result = await invoke(
        "怎么导出工单数据？",
        {
            "thread_id": "general-data-export",
            "user_id": "demo-customer",
            "triage_mode": "rule",
            "generation_mode": "template",
        },
    )

    assert result["ticket"].category == TicketCategory.GENERAL
    assert result["resolution"].evidence[0].document_id == "kb-general-data-export"
    assert "具有管理员权限" in result["messages"][-1].content
    assert "docs.resolveflow.local/support/data-export" in result["messages"][-1].content


@pytest.mark.asyncio
async def test_out_of_scope_question_returns_capability_boundary() -> None:
    result = await invoke(
        "帮我写一段 Python 排序算法代码。",
        {
            "thread_id": "out-of-scope-code",
            "user_id": "demo-customer",
            "triage_mode": "rule",
            "generation_mode": "template",
        },
    )

    assert result["ticket"].category == TicketCategory.GENERAL
    assert "暂时没有找到" in result["messages"][-1].content
    assert "人工客服" in result["messages"][-1].content


@pytest.mark.asyncio
async def test_rejected_refund_resumes_without_execution() -> None:
    graph = workflow.compile(checkpointer=InMemorySaver())
    config = {
        "configurable": {
            "thread_id": "refund-rejected",
            "user_id": "customer-1",
        }
    }
    await graph.ainvoke(
        {"messages": [HumanMessage(content="订单 order-demo-1001 重复扣费了，请退款。")]},
        config,
    )

    result = await graph.ainvoke(
        Command(resume={"approved": False, "reviewer_id": "reviewer-2"}), config
    )

    assert result["approval_history"][-1].status == "rejected"
    assert result["planned_actions"][0].status == ActionStatus.REJECTED
    assert result["ticket"].status == TicketStatus.CLOSED
    assert "没有执行" in result["resolution"].customer_reply


def test_human_approval_revalidates_redis_deserialized_state(monkeypatch) -> None:
    from resolveflow.models import (
        ApprovalRequest,
        EvidenceReference,
        RiskLevel,
        SupportTicket,
        ToolAction,
    )
    from resolveflow.workflow import human_approval

    ticket = SupportTicket(
        ticket_id="ticket-redis",
        customer_id="demo-customer",
        subject="Duplicate charge",
        description="The order was charged twice.",
    )
    action = ToolAction(
        action_id="action-redis",
        tool_name="issue_refund",
        arguments={"customer_id": "demo-customer", "order_id": "order-demo-2001"},
        risk_level=RiskLevel.HIGH,
        requires_approval=True,
        status=ActionStatus.WAITING_APPROVAL,
    )
    approval = ApprovalRequest(
        approval_id="approval-redis",
        action_id=action.action_id,
        reason="Refund requires approval",
    )
    evidence = EvidenceReference(
        document_id="kb-billing-duplicate-charge",
        chunk_id="kb-billing-duplicate-charge-1",
        title="Duplicate charge policy",
        excerpt="A confirmed duplicate charge requires approval.",
        score=0.9,
    )
    monkeypatch.setattr(
        "resolveflow.workflow.interrupt",
        lambda _payload: {"approved": True, "reviewer_id": "reviewer-redis"},
    )

    def redis_constructor(value):
        return {
            "lc": 2,
            "type": "constructor",
            "id": ["resolveflow", "models", value.__class__.__name__],
            "kwargs": value.model_dump(mode="json"),
        }

    result = human_approval(
        {
            "ticket": redis_constructor(ticket),
            "planned_actions": [redis_constructor(action)],
            "pending_approval": redis_constructor(approval),
            "evidence": [redis_constructor(evidence)],
        }
    )

    assert result["approval_history"][0].status == "approved"
    assert result["planned_actions"][0].status == ActionStatus.APPROVED
    assert result["evidence"][0].document_id == "kb-billing-duplicate-charge"
