# ResolveFlow workflow

ResolveFlow uses a stateful LangGraph workflow for ticket triage, Hybrid RAG, business tool
execution, human approval, and auditable persistence.

```text
START
  → ingest_ticket
  → current-turn intent routing
      ├─ order unknown during refund → list_customer_orders → wait for ordinal/order ID → END
      ├─ cancel active refund → close ticket → END
      ├─ capability question → explain supported scope → END
      ├─ switch intent → close previous ticket → create and triage new ticket
      └─ continue current task → triage_ticket → assign team + calculate SLA
      ├─ missing order ID → request_clarification → END
      │                         └─ customer reply → ingest existing ticket → triage_ticket
      └─ actionable → retrieve_knowledge → plan_action
            ├─ safe → execute_action → resolve_ticket → END
            └─ high risk
                 → request_approval
                 → persist_pending_approval
                 → interrupt (Redis checkpoint)
                 → human_approval
                      ├─ reject → resolve_rejection → END
                      └─ approve → execute_action → resolve_ticket → END
```

## Duplicate-charge demo

The fixed demo customer is `demo-customer`, with paid order `order-demo-2001` and two matching
settled payment transactions. The refund policy is stored as
`kb-billing-duplicate-charge` and indexed in Milvus for the `refund` category.

1. Rule or DeepSeek triage separates a read-only refund information request from an explicit refund
   action. Process, eligibility, and timing questions retrieve the review policy and never request
   an order merely to explain the workflow. An explicit action extracts `order_id`; when it is
   missing and the same turn says the customer cannot provide it, `order_lookup_requested` routes
   directly to the customer-scoped order tool. Otherwise the workflow asks for it. In normal mode,
   DeepSeek independently classifies each later
   turn as continue, order lookup, cancellation, capability question, or task switch before it is
   merged, so natural expressions such as forgetting "the number" are not forced back into the
   same refund prompt. Structured validation and rule fallback keep routing deterministic on model
   failure.
   An order lookup calls the customer-scoped tool, stores the returned candidates, and maps replies
   such as `第3个` back to the selected order before resuming the original refund task.
2. BGE-M3 and Milvus retrieve the duplicate-charge policy with its document and chunk IDs.
3. `issue_refund` is planned as a high-risk action and cannot execute immediately.
4. LangGraph persists the pending approval and pauses with a structured `refund_approval`
   interrupt in Redis.
5. FastAPI returns that interrupt to the customer Streamlit view, which renders a waiting state
   without approval controls. A separate reviewer workspace lists the pending ticket.
6. The reviewer submits the decision through the dedicated ticket approval endpoint. The backend
   rejects self-approval and resumes the original customer thread without adding a HumanMessage.
   Redis constructor envelopes are revalidated
   into Pydantic ticket, action, approval, and evidence models at the resume boundary.
7. The business gateway rechecks order ownership, approval state, and two matching settled payment
   rows. The refund points to the later duplicate payment, while the approval ID is its idempotency key.
8. The final response cites the retrieved policy; MySQL stores the ticket, approval, tool result,
   refund, resolution, and field-level evidence payload.

## Storage boundaries

- MySQL owns business truth and audit records.
- `ticket_events` provides an ordered collaboration timeline; an idempotent SLA sweep escalates overdue open tickets to a lead or incident-command queue.
- Milvus owns BGE-M3 dense/sparse knowledge vectors and retrieval metadata.
- Redis owns thread-scoped LangGraph checkpoints and store state, including interrupted runs.
- DeepSeek performs configurable structured triage, current-turn routing, and grounded natural
  response generation; verified facts and programmatic validators constrain business claims, while
  rule and template modes remain available for deterministic regression tests.

## Verification

```powershell
python -m pytest tests/resolveflow tests/service/test_service.py -q -p no:cacheprovider
docker compose exec agent_service python scripts/validate_refund_demo.py
python scripts/e2e_ui_tests.py refund_approval
python scripts/validate_deepseek_e2e.py --confirm-api-cost
```

The last command is opt-in and makes exactly two DeepSeek model calls. The deterministic storage
and browser checks do not spend model tokens.
