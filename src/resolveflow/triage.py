import json
import re
from typing import Literal, cast

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI

from core import get_model, settings
from resolveflow.models import (
    RequestKind,
    SupportTicket,
    TicketCategory,
    TicketPriority,
    TriageDecision,
    TriageSource,
)
from schema.models import DeepseekModelName

CATEGORY_KEYWORDS: tuple[tuple[TicketCategory, tuple[str, ...]], ...] = (
    (TicketCategory.REFUND, ("退款", "退费", "退回", "退钱", "refund")),
    (
        TicketCategory.ORDER,
        (
            "我的订单",
            "哪些订单",
            "订单列表",
            "订单记录",
            "订单号",
            "购买记录",
            "消费记录",
            "order history",
        ),
    ),
    (
        TicketCategory.BILLING,
        ("扣款", "账单", "付款", "支付", "订阅", "续费", "发票", "invoice", "billing"),
    ),
    (
        TicketCategory.ACCOUNT,
        ("账号", "账户", "登录", "密码", "验证码", "邮箱", "权限", "account", "login"),
    ),
    (
        TicketCategory.TECHNICAL,
        (
            "报错",
            "错误",
            "故障",
            "宕机",
            "崩溃",
            "无法使用",
            "接口",
            "超时",
            "安全漏洞",
            "数据泄露",
            "error",
            "bug",
            "outage",
        ),
    ),
    (TicketCategory.COMPLAINT, ("投诉", "不满意", "差评", "客服态度", "complaint")),
)

URGENT_KEYWORDS = (
    "宕机",
    "数据丢失",
    "数据泄露",
    "安全漏洞",
    "所有用户",
    "outage",
    "data loss",
    "security",
)

TRIAGE_SYSTEM_PROMPT = """
你是 ResolveFlow 的客服工单分诊器。仅依据用户提供的工单内容进行判断。
请输出严格 JSON，字段必须符合给定 JSON Schema。不要输出解释、Markdown 或额外字段。

分类定义：
- order：查询当前客户的订单列表、订单号或购买记录
- technical：错误、故障、宕机或功能不可用
- billing：付款、扣款、账单或订阅状态
- account：登录、密码、账号状态或权限
- refund：退款申请，以及退款条件、流程、审核或处理时间咨询
- complaint：对服务质量的投诉
- general：其他一般咨询

只有涉及大面积宕机、数据丢失或安全风险时才标为 urgent。信息不足以选择分类或执行后续处理时，
将 needs_clarification 设为 true，并给出一个简短、具体的 clarification_question。
request_kind 定义：
- information：用户只是在询问退款条件、流程、审核方式或处理时间；
- action：用户明确要求系统发起退款、退费或退钱操作。

只有 action 类型的退款任务必须提取 order_id；information 类型应直接检索政策并回答，不能索要
执行操作才需要的字段。若 action 类型没有订单号，必须请求澄清，不能猜测订单。
如果客户同时明确表示不知道、不记得、找不到订单号，或要求系统查询本人订单，必须将
order_lookup_requested 设为 true，让系统先查询当前客户自己的订单；否则设为 false。
""".strip()

ORDER_ID_PATTERN = re.compile(r"\border-[a-z0-9][a-z0-9-]*\b", re.IGNORECASE)
ERROR_CODE_PATTERN = re.compile(r"(?<!order-)\b[A-Z][A-Z0-9]+-\d{3,5}\b", re.IGNORECASE)
REFUND_ORDER_QUESTION = (
    "为了继续核对退款，我还需要对应的订单号。如果你不记得，可以直接说“查看我的订单”，我来帮你查找。"
)
ORDER_LOOKUP_KEYWORDS = (
    "不知道订单号",
    "不记得订单号",
    "忘记订单号",
    "忘了订单号",
    "找不到订单号",
    "没有订单号",
    "查看我的订单",
    "查询我的订单",
    "查我的订单",
    "我的订单号",
    "有哪些订单",
    "哪些订单",
    "订单列表",
    "订单记录",
    "购买记录",
    "消费记录",
)
CANCEL_KEYWORDS = (
    "取消退款",
    "取消申请",
    "不退款了",
    "不想退款了",
    "不退了",
    "不用退了",
    "算了不退",
)
CAPABILITY_KEYWORDS = (
    "你能做什么",
    "你会做什么",
    "可以做什么",
    "支持什么",
    "有什么功能",
    "怎么使用",
    "你是谁",
    "你好",
)
REFUND_INFORMATION_KEYWORDS = (
    "需要多久",
    "要多久",
    "等多久",
    "多长时间",
    "多久到账",
    "几天到账",
    "处理时间",
    "审核时间",
    "退款流程",
    "流程是什么",
    "什么流程",
    "怎么退款",
    "如何退款",
    "怎么申请",
    "申请流程",
    "退款条件",
    "退款政策",
    "需要什么材料",
)
REFUND_ACTION_KEYWORDS = (
    "我要退款",
    "我想退款",
    "帮我退款",
    "请退款",
    "请退回",
    "给我退款",
    "申请退款",
    "立即退款",
    "马上退款",
    "退钱",
    "退费",
    "退回款项",
    "退回多扣",
)


def extract_order_id(ticket: SupportTicket) -> str | None:
    match = ORDER_ID_PATTERN.search(f"{ticket.subject} {ticket.description}")
    return match.group(0) if match else None


def extract_error_codes(ticket: SupportTicket) -> list[str]:
    text = f"{ticket.subject} {ticket.description}"
    return list(
        dict.fromkeys(match.group(0).upper() for match in ERROR_CODE_PATTERN.finditer(text))
    )


def detect_rule_category(text: str) -> TicketCategory:
    """Classify only the current turn, without carrying earlier ticket text forward."""
    normalized = text.lower()
    for candidate, keywords in CATEGORY_KEYWORDS:
        if any(keyword in normalized for keyword in keywords):
            return candidate
    return TicketCategory.GENERAL


def wants_order_lookup(text: str) -> bool:
    normalized = re.sub(r"\s+", "", text.lower())
    return any(keyword in normalized for keyword in ORDER_LOOKUP_KEYWORDS)


def wants_cancellation(text: str) -> bool:
    normalized = re.sub(r"\s+", "", text.lower())
    return any(keyword in normalized for keyword in CANCEL_KEYWORDS)


def wants_capabilities(text: str) -> bool:
    normalized = re.sub(r"\s+", "", text.lower())
    return detect_rule_category(text) == TicketCategory.GENERAL and any(
        keyword in normalized for keyword in CAPABILITY_KEYWORDS
    )


def detect_request_kind(text: str, category: TicketCategory) -> RequestKind:
    """Separate a policy question from an instruction to perform an operation."""
    if category != TicketCategory.REFUND:
        return RequestKind.ACTION
    normalized = re.sub(r"\s+", "", text.lower())
    if any(keyword in normalized for keyword in REFUND_INFORMATION_KEYWORDS):
        return RequestKind.INFORMATION
    if any(keyword in normalized for keyword in REFUND_ACTION_KEYWORDS):
        return RequestKind.ACTION
    # Ambiguous refund mentions take the read-only path; a financial action must be explicit.
    return RequestKind.INFORMATION


def selected_order_candidate(text: str, candidates: list[str]) -> str | None:
    """Resolve phrases such as '第3个' or '选 2' against the last order list."""
    if not candidates:
        return None
    chinese_digits = {
        "一": 1,
        "二": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
    }
    match = re.search(r"第\s*([1-9一二三四五六七八九])\s*(?:个|笔|条)", text)
    if match is None:
        match = re.fullmatch(
            r"\s*(?:我)?(?:选|选择|要)?\s*([1-9一二三四五六七八九])\s*(?:号|个|笔|条)?(?:订单)?[。.!！]?\s*",
            text,
        )
    if match is None:
        return None
    value = match.group(1)
    index = chinese_digits.get(value, int(value) if value.isdigit() else 0) - 1
    return candidates[index] if 0 <= index < len(candidates) else None


def ground_triage_decision(ticket: SupportTicket, decision: TriageDecision) -> TriageDecision:
    """Fill deterministic identifiers and enforce refund prerequisites."""
    order_id = decision.order_id or extract_order_id(ticket)
    text = f"{ticket.subject} {ticket.description}"
    request_kind = detect_request_kind(text, decision.category)
    order_lookup_requested = False
    updates: dict[str, object] = {
        "order_id": order_id,
        "request_kind": request_kind,
        "order_lookup_requested": order_lookup_requested,
    }
    if decision.category == TicketCategory.REFUND and request_kind == RequestKind.INFORMATION:
        updates.update(needs_clarification=False, clarification_question=None)
    if (
        decision.category == TicketCategory.REFUND
        and request_kind == RequestKind.ACTION
        and not order_id
    ):
        order_lookup_requested = decision.order_lookup_requested or wants_order_lookup(text)
        updates.update(
            needs_clarification=True,
            clarification_question=(
                "请选择需要退款的订单。" if order_lookup_requested else REFUND_ORDER_QUESTION
            ),
            order_lookup_requested=order_lookup_requested,
        )
    return decision.model_copy(update=updates)


def rule_based_triage(ticket: SupportTicket) -> TriageDecision:
    text = f"{ticket.subject} {ticket.description}".lower()
    category = detect_rule_category(text)
    priority = (
        TicketPriority.URGENT
        if any(keyword in text for keyword in URGENT_KEYWORDS)
        else TicketPriority.NORMAL
    )
    decision = TriageDecision(
        category=category,
        request_kind=detect_request_kind(text, category),
        priority=priority,
        confidence=0.7,
        error_codes=extract_error_codes(ticket),
    )
    return ground_triage_decision(ticket, decision)


async def triage_with_deepseek(
    ticket: SupportTicket, model_name: DeepseekModelName
) -> TriageDecision:
    model = cast(ChatOpenAI, get_model(model_name))
    structured_model = model.with_structured_output(TriageDecision, method="json_mode")
    schema = json.dumps(TriageDecision.model_json_schema(), ensure_ascii=False)
    result = await structured_model.ainvoke(
        [
            SystemMessage(content=f"{TRIAGE_SYSTEM_PROMPT}\nJSON Schema:\n{schema}"),
            HumanMessage(content=f"主题：{ticket.subject}\n描述：{ticket.description}"),
        ]
    )
    return ground_triage_decision(ticket, cast(TriageDecision, result))


def _deepseek_model(config: RunnableConfig) -> DeepseekModelName | None:
    value = config.get("configurable", {}).get("model", settings.DEFAULT_MODEL)
    try:
        return DeepseekModelName(value)
    except (TypeError, ValueError):
        return None


async def classify_ticket(
    ticket: SupportTicket, config: RunnableConfig
) -> tuple[TriageDecision, TriageSource, str | None]:
    mode = cast(
        Literal["auto", "rule", "deepseek"],
        config.get("configurable", {}).get("triage_mode", "auto"),
    )
    if mode not in {"auto", "rule", "deepseek"}:
        raise ValueError(f"Unsupported triage_mode: {mode}")
    if mode == "rule":
        return rule_based_triage(ticket), TriageSource.RULE, None

    model_name = _deepseek_model(config)
    should_use_deepseek = mode == "deepseek" or (
        mode == "auto" and model_name is not None and settings.DEEPSEEK_API_KEY is not None
    )
    if not should_use_deepseek:
        return rule_based_triage(ticket), TriageSource.RULE, None
    if settings.DEEPSEEK_API_KEY is None:
        raise ValueError("DEEPSEEK_API_KEY is required when triage_mode is deepseek")

    model_name = model_name or DeepseekModelName.DEEPSEEK_V4_FLASH
    try:
        decision = await triage_with_deepseek(ticket, model_name)
        return decision, TriageSource.DEEPSEEK, None
    except Exception as exc:
        if mode == "deepseek":
            raise
        error = f"DeepSeek triage failed; rule fallback used: {type(exc).__name__}"
        return rule_based_triage(ticket), TriageSource.RULE_FALLBACK, error
