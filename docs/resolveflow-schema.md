# ResolveFlow domain schema

The first domain boundary is intentionally independent from any LLM. Agent nodes, tools, APIs,
and persistence adapters must exchange these validated objects rather than unstructured model
output.

## Core objects

| Object | Responsibility |
| --- | --- |
| `CustomerProfile` | Stable customer identity, products, locale, and learned preferences |
| `SupportTicket` | The issue being handled, including triage, extracted order ID, and lifecycle state |
| `EvidenceReference` | A traceable knowledge-base chunk used by the final answer |
| `ToolAction` | A planned or executed business-system operation with an explicit risk level |
| `ApprovalRequest` | The reviewer decision attached to one risky tool action |
| `ResolutionResult` | Customer-facing response, evidence, confidence, and review flag |
| `ResolveFlowState` | Shared LangGraph state passed across workflow nodes |
| `TicketDetail` | API view of assignment, SLA, escalation level, and ticket timeline |

## Enforced invariants

- Ticket update timestamps cannot predate ticket creation.
- High-risk tool actions must cross an approval boundary.
- Successful actions must contain a result; failed actions must contain an error.
- Pending approvals cannot contain reviewer decision metadata.
- Approved or rejected requests require a reviewer and decision timestamp.
- Retrieval and resolution confidence scores remain in the `[0, 1]` range.
- Unknown fields are rejected instead of being silently discarded.
- Refund triage cannot proceed without an explicit order ID supplied by the customer.
- Refund execution requires two settled transactions matching the requested order amount and currency.
- SLA deadlines are calculated from ticket creation and are never extended during re-triage.
- Ticket creation, assignment, status, approval, action, resolution, and SLA escalation are stored as immutable timeline events.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest tests\resolveflow -q -p no:cacheprovider
.\.venv\Scripts\ruff.exe check src\resolveflow tests\resolveflow
.\.venv\Scripts\pyrefly.exe check src\resolveflow
```
