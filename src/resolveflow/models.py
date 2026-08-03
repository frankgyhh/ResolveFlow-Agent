from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from langgraph.graph import MessagesState
from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(UTC)


class TicketCategory(StrEnum):
    UNKNOWN = "unknown"
    ORDER = "order"
    TECHNICAL = "technical"
    BILLING = "billing"
    ACCOUNT = "account"
    REFUND = "refund"
    COMPLAINT = "complaint"
    GENERAL = "general"


class TicketPriority(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class TicketStatus(StrEnum):
    NEW = "new"
    TRIAGED = "triaged"
    WAITING_CUSTOMER = "waiting_customer"
    IN_PROGRESS = "in_progress"
    WAITING_APPROVAL = "waiting_approval"
    RESOLVED = "resolved"
    CLOSED = "closed"


class RiskLevel(StrEnum):
    READ_ONLY = "read_only"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ActionStatus(StrEnum):
    PLANNED = "planned"
    WAITING_APPROVAL = "waiting_approval"
    APPROVED = "approved"
    EXECUTING = "executing"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REJECTED = "rejected"


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class TriageSource(StrEnum):
    RULE = "rule"
    DEEPSEEK = "deepseek"
    RULE_FALLBACK = "rule_fallback"


class GenerationSource(StrEnum):
    TEMPLATE = "template"
    DEEPSEEK = "deepseek"
    TEMPLATE_FALLBACK = "template_fallback"


class RequestKind(StrEnum):
    ACTION = "action"
    INFORMATION = "information"


class TurnIntent(StrEnum):
    CONTINUE = "continue"
    QUERY_ORDERS = "query_orders"
    CANCEL = "cancel"
    SWITCH = "switch"
    CAPABILITIES = "capabilities"


class DomainModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_assignment=True)


class CustomerProfile(DomainModel):
    customer_id: str = Field(min_length=1)
    display_name: str | None = None
    email: str | None = None
    plan: str | None = None
    products: list[str] = Field(default_factory=list)
    locale: str = "zh-CN"
    preferences: dict[str, Any] = Field(default_factory=dict)


class TriageDecision(DomainModel):
    category: TicketCategory
    request_kind: RequestKind = RequestKind.ACTION
    priority: TicketPriority
    confidence: float = Field(ge=0, le=1)
    product: str | None = None
    order_id: str | None = None
    error_codes: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: str | None = None
    order_lookup_requested: bool = False

    @model_validator(mode="after")
    def validate_clarification(self) -> "TriageDecision":
        if self.needs_clarification and not self.clarification_question:
            raise ValueError("clarification_question is required when clarification is needed")
        if self.order_lookup_requested and (
            self.category != TicketCategory.REFUND or self.request_kind != RequestKind.ACTION
        ):
            raise ValueError("order lookup is only valid for an actionable refund request")
        return self


class GroundedResponse(DomainModel):
    summary: str = Field(min_length=1)
    customer_reply: str = Field(min_length=1)
    recommended_actions: list[str] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)


class TurnDecision(DomainModel):
    intent: TurnIntent
    confidence: float = Field(ge=0, le=1)
    category: TicketCategory | None = None
    reasoning: str | None = None

    @model_validator(mode="after")
    def validate_switch_category(self) -> "TurnDecision":
        if self.intent == TurnIntent.SWITCH and self.category is None:
            raise ValueError("switch intent requires a category")
        return self


class DialogueReply(DomainModel):
    customer_reply: str = Field(min_length=1, max_length=800)


class ApprovalDecision(DomainModel):
    approved: bool
    reviewer_id: str = Field(min_length=1)
    note: str | None = None


class SupportTicket(DomainModel):
    ticket_id: str = Field(min_length=1)
    thread_id: str | None = None
    customer_id: str = Field(min_length=1)
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1)
    category: TicketCategory = TicketCategory.UNKNOWN
    priority: TicketPriority = TicketPriority.NORMAL
    status: TicketStatus = TicketStatus.NEW
    product: str | None = None
    product_version: str | None = None
    order_id: str | None = None
    assignee_team: str | None = None
    assigned_at: datetime | None = None
    sla_due_at: datetime | None = None
    escalation_level: int = Field(default=0, ge=0)
    error_codes: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def validate_timestamps(self) -> "SupportTicket":
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot be earlier than created_at")
        return self


class EvidenceReference(DomainModel):
    document_id: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    excerpt: str = Field(min_length=1)
    score: float = Field(ge=0, le=1)
    url: str | None = Field(default=None, pattern=r"^https?://")
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolAction(DomainModel):
    action_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    risk_level: RiskLevel = RiskLevel.READ_ONLY
    requires_approval: bool = False
    status: ActionStatus = ActionStatus.PLANNED
    result: dict[str, Any] | None = None
    error: str | None = None

    @model_validator(mode="after")
    def validate_approval_boundary(self) -> "ToolAction":
        if self.risk_level == RiskLevel.HIGH and not self.requires_approval:
            raise ValueError("high-risk actions must require approval")
        if self.status == ActionStatus.SUCCEEDED and self.result is None:
            raise ValueError("succeeded actions must include a result")
        if self.status == ActionStatus.FAILED and not self.error:
            raise ValueError("failed actions must include an error")
        return self


class ApprovalRequest(DomainModel):
    approval_id: str = Field(min_length=1)
    action_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    status: ApprovalStatus = ApprovalStatus.PENDING
    requested_at: datetime = Field(default_factory=utc_now)
    reviewer_id: str | None = None
    decided_at: datetime | None = None
    note: str | None = None

    @model_validator(mode="after")
    def validate_decision(self) -> "ApprovalRequest":
        if self.status == ApprovalStatus.PENDING:
            if self.reviewer_id is not None or self.decided_at is not None:
                raise ValueError("pending approvals cannot include decision metadata")
            return self
        if not self.reviewer_id or self.decided_at is None:
            raise ValueError("decided approvals require reviewer_id and decided_at")
        if self.decided_at < self.requested_at:
            raise ValueError("decided_at cannot be earlier than requested_at")
        return self


class ResolutionResult(DomainModel):
    ticket_id: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    customer_reply: str = Field(min_length=1)
    recommended_actions: list[str] = Field(default_factory=list)
    evidence: list[EvidenceReference] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    needs_human_review: bool = False
    resolved_at: datetime = Field(default_factory=utc_now)


CHECKPOINT_ALLOWED_TYPES: tuple[type, ...] = (
    TicketCategory,
    TicketPriority,
    TicketStatus,
    RiskLevel,
    ActionStatus,
    ApprovalStatus,
    TriageSource,
    GenerationSource,
    RequestKind,
    CustomerProfile,
    TriageDecision,
    GroundedResponse,
    TurnIntent,
    TurnDecision,
    DialogueReply,
    ApprovalDecision,
    SupportTicket,
    EvidenceReference,
    ToolAction,
    ApprovalRequest,
    ResolutionResult,
)


class ResolveFlowState(MessagesState, total=False):
    customer: CustomerProfile
    ticket: SupportTicket
    evidence: list[EvidenceReference]
    planned_actions: list[ToolAction]
    pending_approval: ApprovalRequest | None
    approval_history: list[ApprovalRequest]
    resolution: ResolutionResult | None
    retry_count: int
    last_error: str | None
    triage_source: TriageSource
    triage_confidence: float
    clarification_question: str | None
    generation_source: GenerationSource
    request_kind: RequestKind
    order_lookup_requested: bool
    turn_route: Literal["triage", "list_orders", "cancel", "capabilities"] | None
    order_candidates: list[str]
    turn_intent_source: TriageSource
    turn_intent_confidence: float
