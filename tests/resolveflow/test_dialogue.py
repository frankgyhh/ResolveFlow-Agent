import pytest
from langchain_core.runnables import RunnableConfig
from pydantic import SecretStr

from resolveflow.dialogue import (
    classify_conversation_turn,
    ground_turn_decision,
    rule_turn_decision,
)
from resolveflow.models import (
    SupportTicket,
    TicketCategory,
    TicketStatus,
    TriageSource,
    TurnDecision,
    TurnIntent,
)
from schema.models import DeepseekModelName


def active_refund() -> SupportTicket:
    return SupportTicket(
        ticket_id="ticket-dialogue",
        customer_id="demo-customer",
        subject="我想退款",
        description="我想退款",
        category=TicketCategory.REFUND,
        status=TicketStatus.WAITING_CUSTOMER,
    )


def test_rule_turn_router_handles_supported_transitions() -> None:
    assert rule_turn_decision("我不知道订单号，帮我查一下").intent == TurnIntent.QUERY_ORDERS
    assert rule_turn_decision("算了，我不退款了").intent == TurnIntent.CANCEL
    assert rule_turn_decision("你可以做什么？").intent == TurnIntent.CAPABILITIES
    switched = rule_turn_decision("我的账号登录时提示 AUTH-403")
    assert switched.intent == TurnIntent.SWITCH
    assert switched.category == TicketCategory.ACCOUNT


def test_model_switch_to_unsupported_category_is_grounded() -> None:
    decision = TurnDecision(
        intent=TurnIntent.SWITCH,
        category=TicketCategory.GENERAL,
        confidence=0.91,
    )

    grounded = ground_turn_decision("帮我写代码", decision)

    assert grounded.intent == TurnIntent.CONTINUE
    assert grounded.category is None


@pytest.mark.asyncio
async def test_deepseek_is_primary_for_current_turn_intent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_deepseek(*_args):
        return TurnDecision(
            intent=TurnIntent.QUERY_ORDERS,
            confidence=0.94,
            reasoning="The customer needs help finding the order first",
        )

    monkeypatch.setattr("resolveflow.dialogue.settings.DEEPSEEK_API_KEY", SecretStr("test-key"))
    monkeypatch.setattr("resolveflow.dialogue.classify_turn_with_deepseek", fake_deepseek)
    config: RunnableConfig = {
        "configurable": {
            "dialogue_mode": "deepseek",
            "model": DeepseekModelName.DEEPSEEK_V4_FLASH,
        }
    }

    decision, source, error = await classify_conversation_turn(
        "编号不在手边，能先看看我名下买过什么吗？",
        active_refund(),
        config,
    )

    assert decision.intent == TurnIntent.QUERY_ORDERS
    assert decision.confidence == 0.94
    assert source == TriageSource.DEEPSEEK
    assert error is None


@pytest.mark.asyncio
async def test_auto_turn_routing_falls_back_when_deepseek_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def unavailable(*_args):
        raise TimeoutError("provider timeout")

    monkeypatch.setattr("resolveflow.dialogue.settings.DEEPSEEK_API_KEY", SecretStr("test-key"))
    monkeypatch.setattr("resolveflow.dialogue.classify_turn_with_deepseek", unavailable)
    config: RunnableConfig = {
        "configurable": {
            "dialogue_mode": "auto",
            "model": DeepseekModelName.DEEPSEEK_V4_FLASH,
        }
    }

    decision, source, error = await classify_conversation_turn(
        "我不记得订单号，先查一下吧",
        active_refund(),
        config,
    )

    assert decision.intent == TurnIntent.QUERY_ORDERS
    assert source == TriageSource.RULE_FALLBACK
    assert "TimeoutError" in str(error)
