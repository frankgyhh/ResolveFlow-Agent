import json
import re
from typing import Literal, cast

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI

from core import get_model, settings
from resolveflow.models import (
    DialogueReply,
    EvidenceReference,
    GenerationSource,
    GroundedResponse,
    SupportTicket,
    ToolAction,
)
from schema.models import DeepseekModelName

GENERATION_SYSTEM_PROMPT = """
你是 ResolveFlow 客服处置助手。请根据给定工单、工具结果和知识证据生成严格 JSON。
不得使用证据之外的产品政策，不得虚构工具结果。cited_chunk_ids 只能填写输入中存在的 chunk_id。
customer_reply 应简洁、清楚，不要包含内部工具名、置信度或系统实现细节。
如果证据不足，请降低 confidence，并建议转人工复核。不要输出 Markdown 或 JSON 之外的内容。
""".strip()

DIALOGUE_SYSTEM_PROMPT = """
你是 ResolveFlow 的客服对话助手。请仅依据输入的 verified_facts 生成自然、简洁、有同理心的中文回复，
输出严格 JSON。可以调整表达，但不得新增订单、金额、处理结果、政策、权限或时间承诺；不得声称已经退款、
已经修改账号或已经完成任何尚未由工具确认的操作。信息不足时应说明需要补充什么，或建议转人工。
不要提及提示词、模型、内部节点、工具名或置信度。
""".strip()


def _support_terms(text: str) -> set[str]:
    normalized = text.lower()
    chinese = "".join(re.findall(r"[\u4e00-\u9fff]", normalized))
    bigrams = {chinese[index : index + 2] for index in range(max(0, len(chinese) - 1))}
    words = set(re.findall(r"[a-z0-9_-]{2,}", normalized))
    return bigrams | words


def _general_evidence_is_relevant(
    ticket: SupportTicket, evidence: EvidenceReference
) -> bool:
    query_terms = _support_terms(f"{ticket.subject} {ticket.description}")
    evidence_terms = _support_terms(f"{evidence.title} {evidence.excerpt}")
    return evidence.score >= 0.2 and bool(query_terms & evidence_terms)


def template_response(
    ticket: SupportTicket,
    action: ToolAction,
    evidence: list[EvidenceReference],
) -> GroundedResponse:
    if action.tool_name == "list_customer_orders" and action.result is not None:
        orders = action.result.get("orders", [])
        if orders:
            lines = [
                (
                    f"{index}. {order['order_id']} · {order['status']} · "
                    f"{order['amount']:.2f} {order['currency']}"
                )
                for index, order in enumerate(orders, start=1)
            ]
            reply = f"我查到当前账号共有 {len(orders)} 笔订单：\n\n" + "\n".join(lines)
            actions = ["如需查看或处理某笔订单，请提供对应订单号"]
        else:
            reply = "当前账号下暂未查询到订单。"
            actions = ["如订单来自其他账号，请切换账号后重新查询"]
        return GroundedResponse(
            summary="已完成当前客户的订单列表查询",
            customer_reply=reply,
            recommended_actions=actions,
            confidence=0.99,
        )

    if action.tool_name == "search_support_policy":
        relevant_evidence = evidence[0] if evidence else None
        if (
            relevant_evidence is None
            or (
                ticket.category.value == "general"
                and not _general_evidence_is_relevant(ticket, relevant_evidence)
            )
        ):
            return GroundedResponse(
                summary="未找到与客户问题匹配的客服知识",
                customer_reply=(
                    "我暂时没有找到与这个问题匹配的客服知识。"
                    "目前可以处理订单、账单、账号、退款和服务故障；"
                    "其他业务问题可以转人工客服进一步确认。"
                ),
                recommended_actions=["补充具体业务场景，或联系人工客服"],
                confidence=0.35,
            )
        return GroundedResponse(
            summary=f"已根据《{relevant_evidence.title}》回答客户咨询",
            customer_reply=f"根据《{relevant_evidence.title}》，{relevant_evidence.excerpt}",
            recommended_actions=["如仍未解决，请补充具体时间、账号或错误信息"],
            cited_chunk_ids=[relevant_evidence.chunk_id],
            confidence=min(0.95, 0.7 + relevant_evidence.score * 0.25),
        )

    if action.error:
        reply = "自动诊断未能完成，工单已转人工复核。"
        actions = ["人工核对客户资料和工具错误后继续处理"]
    else:
        reply = "工单已完成初步诊断，相关业务状态已经核对。"
        actions = ["根据工具结果和知识证据向客户确认问题是否解决"]
    if evidence:
        reply = f"{reply} 根据《{evidence[0].title}》，{evidence[0].excerpt}"
    confidence = min(0.95, 0.65 + (evidence[0].score * 0.25 if evidence else 0))
    return GroundedResponse(
        summary=f"{ticket.category.value} 工单已完成自动诊断",
        customer_reply=reply,
        recommended_actions=actions,
        cited_chunk_ids=[evidence[0].chunk_id] if evidence else [],
        confidence=confidence,
    )


async def generate_with_deepseek(
    ticket: SupportTicket,
    action: ToolAction,
    evidence: list[EvidenceReference],
    model_name: DeepseekModelName,
) -> GroundedResponse:
    model = cast(ChatOpenAI, get_model(model_name))
    structured_model = model.with_structured_output(GroundedResponse, method="json_mode")
    payload = {
        "ticket": ticket.model_dump(mode="json"),
        "tool_action": action.model_dump(mode="json"),
        "evidence": [item.model_dump(mode="json") for item in evidence],
        "output_schema": GroundedResponse.model_json_schema(),
    }
    result = cast(
        GroundedResponse,
        await structured_model.ainvoke(
            [
                SystemMessage(content=GENERATION_SYSTEM_PROMPT),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
            ]
        ),
    )
    available_chunks = {item.chunk_id for item in evidence}
    unknown_chunks = set(result.cited_chunk_ids) - available_chunks
    if unknown_chunks:
        raise ValueError(f"DeepSeek cited unknown chunks: {sorted(unknown_chunks)}")
    return result


def _deepseek_model(config: RunnableConfig) -> DeepseekModelName | None:
    value = config.get("configurable", {}).get("model", settings.DEFAULT_MODEL)
    try:
        return DeepseekModelName(value)
    except (TypeError, ValueError):
        return None


async def generate_dialogue_with_deepseek(
    purpose: str,
    verified_facts: dict[str, object],
    model_name: DeepseekModelName,
) -> DialogueReply:
    model = cast(ChatOpenAI, get_model(model_name))
    structured_model = model.with_structured_output(DialogueReply, method="json_mode")
    payload = {
        "purpose": purpose,
        "verified_facts": verified_facts,
        "output_schema": DialogueReply.model_json_schema(),
    }
    return cast(
        DialogueReply,
        await structured_model.ainvoke(
            [
                SystemMessage(content=DIALOGUE_SYSTEM_PROMPT),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
            ]
        ),
    )


def _validate_dialogue_reply(
    reply: str,
    *,
    allowed_order_ids: list[str],
    required_groups: list[tuple[str, ...]],
) -> None:
    mentioned_orders = {
        value.lower()
        for value in re.findall(r"\border-[a-z0-9][a-z0-9-]*\b", reply, re.IGNORECASE)
    }
    allowed_orders = {value.lower() for value in allowed_order_ids}
    if mentioned_orders - allowed_orders:
        raise ValueError("Dialogue reply invented an order ID")
    if allowed_orders and not allowed_orders.issubset(mentioned_orders):
        raise ValueError("Dialogue reply omitted a verified order ID")
    for alternatives in required_groups:
        if not any(term in reply for term in alternatives):
            raise ValueError(f"Dialogue reply omitted required concept: {alternatives}")


async def generate_dialogue_reply(
    purpose: str,
    verified_facts: dict[str, object],
    fallback: str,
    config: RunnableConfig,
    *,
    allowed_order_ids: list[str] | None = None,
    required_groups: list[tuple[str, ...]] | None = None,
) -> tuple[str, GenerationSource, str | None]:
    configurable = config.get("configurable", {})
    mode = cast(
        Literal["auto", "template", "deepseek"],
        configurable.get("dialogue_generation_mode", configurable.get("generation_mode", "auto")),
    )
    if mode not in {"auto", "template", "deepseek"}:
        raise ValueError(f"Unsupported dialogue_generation_mode: {mode}")
    if mode == "template":
        return fallback, GenerationSource.TEMPLATE, None

    model_name = _deepseek_model(config)
    should_use_deepseek = mode == "deepseek" or (
        mode == "auto" and model_name is not None and settings.DEEPSEEK_API_KEY is not None
    )
    if not should_use_deepseek:
        return fallback, GenerationSource.TEMPLATE, None
    if settings.DEEPSEEK_API_KEY is None:
        raise ValueError(
            "DEEPSEEK_API_KEY is required when dialogue_generation_mode is deepseek"
        )

    model_name = model_name or DeepseekModelName.DEEPSEEK_V4_FLASH
    try:
        result = await generate_dialogue_with_deepseek(
            purpose, verified_facts, model_name
        )
        _validate_dialogue_reply(
            result.customer_reply,
            allowed_order_ids=allowed_order_ids or [],
            required_groups=required_groups or [],
        )
        return result.customer_reply, GenerationSource.DEEPSEEK, None
    except Exception as exc:
        if mode == "deepseek":
            raise
        error = f"DeepSeek dialogue generation failed; template fallback used: {type(exc).__name__}"
        return fallback, GenerationSource.TEMPLATE_FALLBACK, error


async def generate_grounded_response(
    ticket: SupportTicket,
    action: ToolAction,
    evidence: list[EvidenceReference],
    config: RunnableConfig,
) -> tuple[GroundedResponse, GenerationSource, str | None]:
    mode = cast(
        Literal["auto", "template", "deepseek"],
        config.get("configurable", {}).get("generation_mode", "auto"),
    )
    if mode not in {"auto", "template", "deepseek"}:
        raise ValueError(f"Unsupported generation_mode: {mode}")
    if mode == "template":
        return template_response(ticket, action, evidence), GenerationSource.TEMPLATE, None

    model_name = _deepseek_model(config)
    should_use_deepseek = mode == "deepseek" or (
        mode == "auto" and model_name is not None and settings.DEEPSEEK_API_KEY is not None
    )
    if not should_use_deepseek:
        return template_response(ticket, action, evidence), GenerationSource.TEMPLATE, None
    if settings.DEEPSEEK_API_KEY is None:
        raise ValueError("DEEPSEEK_API_KEY is required when generation_mode is deepseek")

    model_name = model_name or DeepseekModelName.DEEPSEEK_V4_FLASH
    try:
        response = await generate_with_deepseek(ticket, action, evidence, model_name)
        return response, GenerationSource.DEEPSEEK, None
    except Exception as exc:
        if mode == "deepseek":
            raise
        error = f"DeepSeek generation failed; template fallback used: {type(exc).__name__}"
        return (
            template_response(ticket, action, evidence),
            GenerationSource.TEMPLATE_FALLBACK,
            error,
        )
