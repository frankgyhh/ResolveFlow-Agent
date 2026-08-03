import json
from typing import Literal, cast

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI

from core import get_model, settings
from resolveflow.models import (
    SupportTicket,
    TicketCategory,
    TriageSource,
    TurnDecision,
    TurnIntent,
)
from resolveflow.triage import (
    detect_rule_category,
    wants_cancellation,
    wants_capabilities,
    wants_order_lookup,
)
from schema.models import DeepseekModelName

TURN_SYSTEM_PROMPT = """
你是 ResolveFlow 的多轮对话意图路由器。请结合“当前正在处理的工单”和“客户最新一句话”，
输出严格 JSON，不要生成客服回复，不要补充或猜测订单号。

intent 定义：
- query_orders：客户不知道订单号、希望查看本人订单或购买记录；
- cancel：客户明确取消当前退款或当前申请；
- switch：客户开始处理与当前退款不同的新客服问题，此时 category 必须填写；
- capabilities：客户询问助手身份、能力或使用方式；
- continue：客户继续原任务、补充普通信息，或当前表达仍有歧义。

category 只能描述客服业务类别。不要将聊天、写代码、天气等超范围请求虚构成客服业务。
不要承诺退款、赔偿、账号修改或任何尚未由业务工具确认的结果。
""".strip()


def rule_turn_decision(text: str) -> TurnDecision:
    if wants_cancellation(text):
        return TurnDecision(intent=TurnIntent.CANCEL, confidence=0.99)
    if wants_order_lookup(text):
        return TurnDecision(intent=TurnIntent.QUERY_ORDERS, confidence=0.95)
    if wants_capabilities(text):
        return TurnDecision(intent=TurnIntent.CAPABILITIES, confidence=0.95)

    category = detect_rule_category(text)
    if category == TicketCategory.ORDER:
        return TurnDecision(intent=TurnIntent.QUERY_ORDERS, confidence=0.8)
    if category not in {
        TicketCategory.GENERAL,
        TicketCategory.UNKNOWN,
        TicketCategory.REFUND,
    }:
        return TurnDecision(
            intent=TurnIntent.SWITCH,
            category=category,
            confidence=0.8,
        )
    return TurnDecision(intent=TurnIntent.CONTINUE, confidence=0.65)


def ground_turn_decision(text: str, decision: TurnDecision) -> TurnDecision:
    """Constrain model routing to supported state transitions."""
    if decision.intent == TurnIntent.SWITCH:
        category = decision.category
        if category == TicketCategory.ORDER:
            return decision.model_copy(
                update={"intent": TurnIntent.QUERY_ORDERS, "category": None}
            )
        if category in {
            None,
            TicketCategory.GENERAL,
            TicketCategory.UNKNOWN,
            TicketCategory.REFUND,
        }:
            return decision.model_copy(
                update={"intent": TurnIntent.CONTINUE, "category": None}
            )
    if decision.confidence < 0.55:
        fallback = rule_turn_decision(text)
        return fallback.model_copy(update={"reasoning": "low-confidence model fallback"})
    return decision


async def classify_turn_with_deepseek(
    text: str,
    active_ticket: SupportTicket,
    model_name: DeepseekModelName,
) -> TurnDecision:
    model = cast(ChatOpenAI, get_model(model_name))
    structured_model = model.with_structured_output(TurnDecision, method="json_mode")
    payload = {
        "active_ticket": {
            "category": active_ticket.category.value,
            "status": active_ticket.status.value,
            "subject": active_ticket.subject,
            "missing_order_id": active_ticket.order_id is None,
        },
        "latest_customer_message": text,
        "output_schema": TurnDecision.model_json_schema(),
    }
    result = cast(
        TurnDecision,
        await structured_model.ainvoke(
            [
                SystemMessage(content=TURN_SYSTEM_PROMPT),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
            ]
        ),
    )
    return ground_turn_decision(text, result)


def _deepseek_model(config: RunnableConfig) -> DeepseekModelName | None:
    value = config.get("configurable", {}).get("model", settings.DEFAULT_MODEL)
    try:
        return DeepseekModelName(value)
    except (TypeError, ValueError):
        return None


async def classify_conversation_turn(
    text: str,
    active_ticket: SupportTicket,
    config: RunnableConfig,
) -> tuple[TurnDecision, TriageSource, str | None]:
    configurable = config.get("configurable", {})
    mode = cast(
        Literal["auto", "rule", "deepseek"],
        configurable.get("dialogue_mode", configurable.get("triage_mode", "auto")),
    )
    if mode not in {"auto", "rule", "deepseek"}:
        raise ValueError(f"Unsupported dialogue_mode: {mode}")
    if mode == "rule":
        return rule_turn_decision(text), TriageSource.RULE, None

    model_name = _deepseek_model(config)
    should_use_deepseek = mode == "deepseek" or (
        mode == "auto" and model_name is not None and settings.DEEPSEEK_API_KEY is not None
    )
    if not should_use_deepseek:
        return rule_turn_decision(text), TriageSource.RULE, None
    if settings.DEEPSEEK_API_KEY is None:
        raise ValueError("DEEPSEEK_API_KEY is required when dialogue_mode is deepseek")

    model_name = model_name or DeepseekModelName.DEEPSEEK_V4_FLASH
    try:
        decision = await classify_turn_with_deepseek(text, active_ticket, model_name)
        return decision, TriageSource.DEEPSEEK, None
    except Exception as exc:
        if mode == "deepseek":
            raise
        error = f"DeepSeek turn routing failed; rule fallback used: {type(exc).__name__}"
        return rule_turn_decision(text), TriageSource.RULE_FALLBACK, error
