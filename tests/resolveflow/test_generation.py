import pytest
from langchain_core.runnables import RunnableConfig
from pydantic import SecretStr

from resolveflow import (
    ActionStatus,
    DialogueReply,
    EvidenceReference,
    GenerationSource,
    GroundedResponse,
    SupportTicket,
    TicketCategory,
    ToolAction,
)
from resolveflow.generation import (
    generate_dialogue_reply,
    generate_grounded_response,
    template_response,
)
from schema.models import DeepseekModelName


def fixtures():
    ticket = SupportTicket(
        ticket_id="ticket-1",
        customer_id="customer-1",
        subject="专业版权益未生效",
        description="订单已经支付",
        category=TicketCategory.BILLING,
    )
    action = ToolAction(
        action_id="action-1",
        tool_name="lookup_subscription",
        status=ActionStatus.SUCCEEDED,
        result={"subscription_status": "active"},
    )
    evidence = EvidenceReference(
        document_id="doc-1",
        chunk_id="chunk-1",
        title="订阅同步",
        excerpt="支付后权益通常在十分钟内同步。",
        score=0.9,
        url="https://docs.resolveflow.local/billing/sync",
    )
    return ticket, action, [evidence]


def test_template_response_is_grounded() -> None:
    ticket, action, evidence = fixtures()

    result = template_response(ticket, action, evidence)

    assert result.cited_chunk_ids == ["chunk-1"]
    assert "十分钟" in result.customer_reply


@pytest.mark.asyncio
async def test_deepseek_generation_path_is_selectable(monkeypatch: pytest.MonkeyPatch) -> None:
    ticket, action, evidence = fixtures()

    async def fake_generation(*_args):
        return GroundedResponse(
            summary="订阅权益同步延迟",
            customer_reply="订单有效，建议等待权益同步。",
            recommended_actions=["十分钟后刷新会话"],
            cited_chunk_ids=["chunk-1"],
            confidence=0.93,
        )

    monkeypatch.setattr("resolveflow.generation.settings.DEEPSEEK_API_KEY", SecretStr("test-key"))
    monkeypatch.setattr("resolveflow.generation.generate_with_deepseek", fake_generation)
    config: RunnableConfig = {
        "configurable": {
            "generation_mode": "deepseek",
            "model": DeepseekModelName.DEEPSEEK_V4_FLASH,
        }
    }

    result, source, error = await generate_grounded_response(ticket, action, evidence, config)

    assert source == GenerationSource.DEEPSEEK
    assert result.confidence == 0.93
    assert error is None


@pytest.mark.asyncio
async def test_deepseek_generates_natural_but_grounded_dialogue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_dialogue(*_args):
        return DialogueReply(
            customer_reply=(
                "没关系，我已经查到 order-demo-2001 和 order-demo-2002。"
                "告诉我你想处理哪一笔，我会继续提交退款申请。"
            )
        )

    monkeypatch.setattr("resolveflow.generation.settings.DEEPSEEK_API_KEY", SecretStr("test-key"))
    monkeypatch.setattr(
        "resolveflow.generation.generate_dialogue_with_deepseek", fake_dialogue
    )
    config: RunnableConfig = {
        "configurable": {
            "dialogue_generation_mode": "deepseek",
            "model": DeepseekModelName.DEEPSEEK_V4_FLASH,
        }
    }

    reply, source, error = await generate_dialogue_reply(
        "present_verified_order_options_for_refund",
        {"orders": ["order-demo-2001", "order-demo-2002"]},
        "fallback",
        config,
        allowed_order_ids=["order-demo-2001", "order-demo-2002"],
    )

    assert reply.startswith("没关系")
    assert source == GenerationSource.DEEPSEEK
    assert error is None


@pytest.mark.asyncio
async def test_auto_dialogue_falls_back_if_model_invents_business_fact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def hallucinated(*_args):
        return DialogueReply(customer_reply="我查到 order-fake-999，可以直接退款。")

    monkeypatch.setattr("resolveflow.generation.settings.DEEPSEEK_API_KEY", SecretStr("test-key"))
    monkeypatch.setattr(
        "resolveflow.generation.generate_dialogue_with_deepseek", hallucinated
    )
    config: RunnableConfig = {
        "configurable": {
            "dialogue_generation_mode": "auto",
            "model": DeepseekModelName.DEEPSEEK_V4_FLASH,
        }
    }

    reply, source, error = await generate_dialogue_reply(
        "present_verified_order_options_for_refund",
        {"orders": ["order-demo-2001"]},
        "已查到 order-demo-2001，请选择该订单。",
        config,
        allowed_order_ids=["order-demo-2001"],
    )

    assert reply == "已查到 order-demo-2001，请选择该订单。"
    assert source == GenerationSource.TEMPLATE_FALLBACK
    assert "ValueError" in str(error)
