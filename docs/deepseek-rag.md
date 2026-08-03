# DeepSeek, RAG, and tool architecture

## DeepSeek integration

ResolveFlow uses `deepseek-v4-flash` through DeepSeek's OpenAI-compatible API. Ticket triage,
current-turn routing, grounded response generation, and conversational rephrasing use JSON Mode
with Pydantic validation. Runtime configuration supports three modes:

- `auto`: use DeepSeek when the selected model and API key are available, otherwise use the
  deterministic baseline;
- `rule` / `template`: always use the offline deterministic path;
- `deepseek`: require DeepSeek and surface API or validation failures instead of hiding them.

Every result records whether it came from DeepSeek, the deterministic baseline, or a fallback.
The API key belongs only in the ignored local `.env` file.

`dialogue_mode` controls current-turn routing and defaults to `triage_mode`; it distinguishes
continuing the active task, querying the current customer's orders, cancellation, capability
questions, and switching to a new support category. `dialogue_generation_mode` controls natural
rephrasing and defaults to `generation_mode`. The deterministic demo keeps both inherited modes on
the offline rule/template path.

Triage also emits a structured `request_kind`. A refund `information` request retrieves policy
evidence and explains review and timing boundaries through a read-only tool. A refund `action`
request collects the order ID and enters the approval workflow. The structured
`order_lookup_requested` field captures a composite request such as “I want a refund but do not
know the order number”, allowing the first graph run to list the current customer's orders before
resuming the refund task. Deterministic grounding gives
process/timing language precedence over financial execution, so an ambiguous model decision cannot
turn a policy question into a refund operation.

## Natural dialogue with business boundaries

The model does not receive authority to execute business operations. It receives a purpose and a
small `verified_facts` object produced by the workflow, RAG, or deterministic business tools, then
returns only a Pydantic-validated customer reply. It may change tone and wording, but it may not
invent orders, amounts, policies, permissions, completion states, or time guarantees.

For order-selection replies, ResolveFlow extracts every mentioned order ID and rejects unknown or
omitted verified IDs. Safety-critical replies also require explicit concepts such as cancellation
and non-execution of funds. Invalid output, an unavailable model, or an API failure falls back to a
safe template in `auto` mode. Refund execution remains behind deterministic ownership, payment,
amount, idempotency, and human-approval checks regardless of what the model says.

## Evidence-grounded generation

The final resolution prompt receives only the validated ticket, completed tool action, and
retrieved evidence. DeepSeek must return cited chunk IDs. ResolveFlow rejects any chunk ID that was
not in the retrieved Top-K set, then appends links from the trusted evidence objects rather than
links invented by the model.

## Milvus Hybrid RAG

The Docker backend uses BGE-M3 to generate dense and sparse vectors in a single inference pass.
Milvus stores both vector fields, applies ticket-category metadata filtering to each ANN request,
and combines the results with a weighted ranker. Returned evidence includes document ID, chunk ID,
excerpt, URL, score, product, category, and retrieval strategy metadata.

The collection is created and seeded automatically when empty. Running
`python scripts/index_knowledge.py --rebuild` explicitly recreates only the configured ResolveFlow
collection when source documents change.

## Offline retrieval baseline

The offline retriever combines normalized BM25 and hashed character-vector cosine scores. It
supports category metadata filtering and returns document ID, chunk ID, excerpt, URL, score, and
retrieval metadata. This baseline is intentionally dependency-free and reproducible; it is not
presented as a replacement for a production multilingual embedding model.

## Business tools

Subscription, account, order, and service-state queries run through an async MySQL business
repository in Docker, with a JSON implementation retained for deterministic tests. MySQL also
persists tickets, approvals, refunds, tool execution audits, and resolutions. Read-only operations
can execute automatically. Refund is a high-risk
operation and cannot execute until LangGraph resumes from an explicit human approval interrupt.
The refund tool also verifies that the selected paid order has a confirmed duplicate-charge flag;
approval alone is not enough to bypass business validation, and approval ID is an idempotency key.
The same read-only capabilities are
exposed as LangChain tools for later ReAct experiments.

## Human-in-the-loop

Refund requests create and persist an `ApprovalRequest`, then pause with `interrupt()`. A reviewer
resumes the same thread with `Command(resume=...)`. Approval executes a data-backed refund action;
rejection closes the ticket without performing a financial operation. Reviewer, timestamp, note,
and final decision are retained in approval history. HTTP clients submit the structured decision
through `interrupt_response`, while the service preserves string-based resumption for backward
compatibility with other agents.

## Verified online path

The Docker deployment has been verified against the real `deepseek-v4-flash` API for structured
triage and evidence-grounded generation. End-to-end checks cover subscription diagnosis, approved
refund, rejected refund, and rejection of an approved request when the underlying order lacks a
confirmed duplicate charge. API keys remain local in the ignored `.env` file.
