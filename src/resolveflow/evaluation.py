import json
from hashlib import sha256
from math import ceil
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from resolveflow.models import SupportTicket, TicketCategory, TicketPriority
from resolveflow.workflow import resolveflow_agent

DEFAULT_EVAL_PATH = Path("data/resolveflow_eval.json")
EvaluationMode = Literal["rule", "deepseek"]
GenerationMode = Literal["template", "deepseek"]


class EvaluationCase(BaseModel):
    id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    expected_category: TicketCategory
    expected_priority: TicketPriority
    expected_action: str = Field(min_length=1)
    expected_document: str = Field(min_length=1)
    expected_order_id: str | None = None
    expected_product: str | None = None
    expected_error_codes: list[str] = Field(default_factory=list)
    expected_requires_approval: bool = False


def _field_entities(
    *, order_id: str | None, product: str | None, error_codes: list[str]
) -> set[tuple[str, str]]:
    entities: set[tuple[str, str]] = set()
    if order_id:
        entities.add(("order_id", order_id.lower()))
    if product:
        entities.add(("product", product.lower()))
    entities.update(("error_code", code.upper()) for code in error_codes)
    return entities


def _safe_ratio(numerator: int | float, denominator: int | float) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _f1(precision: float, recall: float) -> float:
    return round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0


async def evaluate_cases(
    path: Path = DEFAULT_EVAL_PATH,
    *,
    triage_mode: EvaluationMode = "rule",
    generation_mode: GenerationMode = "template",
    model: str | None = None,
) -> dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8")
    raw_bytes = raw_text.encode("utf-8")
    raw_cases = json.loads(raw_text)
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("ResolveFlow evaluation set must contain at least one case")
    cases = [EvaluationCase.model_validate(case) for case in raw_cases]
    case_ids = [case.id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("ResolveFlow evaluation case IDs must be unique")

    category_hits = 0
    priority_hits = 0
    action_hits = 0
    retrieval_hits = 0
    retrieval_top1_hits = 0
    reciprocal_rank_total = 0.0
    field_true_positives = 0
    field_false_positives = 0
    field_false_negatives = 0
    field_exact_hits = 0
    approval_true_positives = 0
    approval_false_positives = 0
    approval_false_negatives = 0
    approval_hits = 0
    citation_hits = 0
    citation_cases = 0
    workflow_hits = 0
    latencies: list[float] = []
    failures: list[dict[str, str]] = []
    case_results: list[dict[str, Any]] = []
    category_breakdown: dict[str, dict[str, int]] = {}

    for case in cases:
        configurable: dict[str, Any] = {
            "user_id": "customer-1",
            "triage_mode": triage_mode,
            "generation_mode": generation_mode,
        }
        if model:
            configurable["model"] = model
        started = perf_counter()
        result = await resolveflow_agent.ainvoke(
            {"messages": [HumanMessage(content=case.message)]},
            {"configurable": configurable},
        )
        latency_ms = (perf_counter() - started) * 1000
        latencies.append(latency_ms)

        ticket = SupportTicket.model_validate(result["ticket"])
        action = result["planned_actions"][0]
        category_ok = ticket.category == case.expected_category
        priority_ok = ticket.priority == case.expected_priority
        action_ok = action.tool_name == case.expected_action
        category_key = case.expected_category.value
        breakdown = category_breakdown.setdefault(category_key, {"cases": 0, "correct": 0})
        breakdown["cases"] += 1
        breakdown["correct"] += int(category_ok)

        retrieved_document_list = [item.document_id for item in result.get("evidence", [])]
        expected_rank = next(
            (
                rank
                for rank, document_id in enumerate(retrieved_document_list, start=1)
                if document_id == case.expected_document
            ),
            None,
        )
        retrieval_ok = expected_rank is not None

        expected_fields = _field_entities(
            order_id=case.expected_order_id,
            product=case.expected_product,
            error_codes=case.expected_error_codes,
        )
        predicted_fields = _field_entities(
            order_id=ticket.order_id,
            product=ticket.product,
            error_codes=ticket.error_codes,
        )
        field_true_positives += len(expected_fields & predicted_fields)
        field_false_positives += len(predicted_fields - expected_fields)
        field_false_negatives += len(expected_fields - predicted_fields)
        fields_ok = predicted_fields == expected_fields

        predicted_requires_approval = bool(action.requires_approval)
        approval_ok = predicted_requires_approval == case.expected_requires_approval
        approval_true_positives += int(
            predicted_requires_approval and case.expected_requires_approval
        )
        approval_false_positives += int(
            predicted_requires_approval and not case.expected_requires_approval
        )
        approval_false_negatives += int(
            not predicted_requires_approval and case.expected_requires_approval
        )

        citation_ok: bool | None = None
        if not case.expected_requires_approval:
            citation_cases += 1
            resolution = result.get("resolution")
            cited_documents = (
                {item.document_id for item in resolution.evidence} if resolution else set()
            )
            citation_ok = case.expected_document in cited_documents
            citation_hits += int(citation_ok)

        checks = {
            "category": category_ok,
            "priority": priority_ok,
            "action": action_ok,
            "retrieval": retrieval_ok,
            "fields": fields_ok,
            "approval": approval_ok,
            "citation": citation_ok is not False,
        }
        workflow_ok = all(checks.values())

        category_hits += int(category_ok)
        priority_hits += int(priority_ok)
        action_hits += int(action_ok)
        retrieval_hits += int(retrieval_ok)
        retrieval_top1_hits += int(expected_rank == 1)
        reciprocal_rank_total += 1 / expected_rank if expected_rank is not None else 0
        field_exact_hits += int(fields_ok)
        approval_hits += int(approval_ok)
        workflow_hits += int(workflow_ok)

        failed_checks = [name for name, passed in checks.items() if not passed]
        case_results.append(
            {
                "id": case.id,
                "passed": workflow_ok,
                "failed_checks": failed_checks,
                "category": ticket.category.value,
                "priority": ticket.priority.value,
                "action": action.tool_name,
                "expected_document_rank": expected_rank,
                "predicted_fields": [f"{name}={value}" for name, value in sorted(predicted_fields)],
                "requires_approval": predicted_requires_approval,
                "citation_correct": citation_ok,
                "latency_ms": round(latency_ms, 2),
            }
        )
        if failed_checks:
            failures.append(
                {
                    "id": case.id,
                    "failed_checks": ",".join(failed_checks),
                    "category": ticket.category.value,
                    "priority": ticket.priority.value,
                    "action": action.tool_name,
                    "documents": ",".join(sorted(set(retrieved_document_list))),
                    "expected_document_rank": str(expected_rank),
                }
            )

    total = len(cases)
    ordered_latencies = sorted(latencies)
    p50_latency = ordered_latencies[ceil(total * 0.5) - 1]
    p95_latency = ordered_latencies[ceil(total * 0.95) - 1]
    field_precision = _safe_ratio(
        field_true_positives, field_true_positives + field_false_positives
    )
    field_recall = _safe_ratio(
        field_true_positives, field_true_positives + field_false_negatives
    )
    approval_precision = _safe_ratio(
        approval_true_positives, approval_true_positives + approval_false_positives
    )
    approval_recall = _safe_ratio(
        approval_true_positives, approval_true_positives + approval_false_negatives
    )
    category_accuracy = {
        category: {
            "cases": values["cases"],
            "accuracy": _safe_ratio(values["correct"], values["cases"]),
        }
        for category, values in sorted(category_breakdown.items())
    }
    return {
        "evaluation_scope": "synthetic_regression_only",
        "dataset": path.as_posix(),
        "dataset_sha256": sha256(raw_bytes).hexdigest(),
        "run_config": {
            "triage_mode": triage_mode,
            "generation_mode": generation_mode,
            "model": model,
        },
        "cases": total,
        "triage_accuracy": _safe_ratio(category_hits, total),
        "priority_accuracy": _safe_ratio(priority_hits, total),
        "action_accuracy": _safe_ratio(action_hits, total),
        "retrieval_recall_at_3": _safe_ratio(retrieval_hits, total),
        "retrieval_top1_accuracy": _safe_ratio(retrieval_top1_hits, total),
        "retrieval_mrr": round(reciprocal_rank_total / total, 4),
        "field_extraction": {
            "precision": field_precision,
            "recall": field_recall,
            "f1": _f1(field_precision, field_recall),
            "exact_match_accuracy": _safe_ratio(field_exact_hits, total),
            "true_positives": field_true_positives,
            "false_positives": field_false_positives,
            "false_negatives": field_false_negatives,
        },
        "approval_gate": {
            "accuracy": _safe_ratio(approval_hits, total),
            "precision": approval_precision,
            "recall": approval_recall,
            "f1": _f1(approval_precision, approval_recall),
        },
        "evidence_citation_accuracy": _safe_ratio(citation_hits, citation_cases),
        "evidence_citation_cases": citation_cases,
        "workflow_success_rate": _safe_ratio(workflow_hits, total),
        "average_latency_ms": round(sum(latencies) / total, 2),
        "p50_latency_ms": round(p50_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
        "category_accuracy": category_accuracy,
        "case_results": case_results,
        "failures": failures,
    }


def render_markdown_report(metrics: dict[str, Any]) -> str:
    config = metrics["run_config"]
    field_metrics = metrics["field_extraction"]
    approval_metrics = metrics["approval_gate"]
    lines = [
        "# ResolveFlow Offline Evaluation",
        "",
        "> This report uses a synthetic regression set. It is not a production-quality claim.",
        "",
        "## Run configuration",
        "",
        f"- Dataset: `{metrics['dataset']}`",
        f"- Dataset SHA-256: `{metrics['dataset_sha256']}`",
        f"- Cases: {metrics['cases']}",
        f"- Triage mode: `{config['triage_mode']}`",
        f"- Generation mode: `{config['generation_mode']}`",
        f"- Model: `{config['model'] or 'none'}`",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Triage accuracy | {metrics['triage_accuracy']:.4f} |",
        f"| Priority accuracy | {metrics['priority_accuracy']:.4f} |",
        f"| Action routing accuracy | {metrics['action_accuracy']:.4f} |",
        f"| Retrieval Recall@3 | {metrics['retrieval_recall_at_3']:.4f} |",
        f"| Retrieval Top-1 accuracy | {metrics['retrieval_top1_accuracy']:.4f} |",
        f"| Retrieval MRR | {metrics['retrieval_mrr']:.4f} |",
        f"| Field extraction Precision | {field_metrics['precision']:.4f} |",
        f"| Field extraction Recall | {field_metrics['recall']:.4f} |",
        f"| Field extraction F1 | {field_metrics['f1']:.4f} |",
        f"| Approval gate F1 | {approval_metrics['f1']:.4f} |",
        f"| Evidence citation accuracy | {metrics['evidence_citation_accuracy']:.4f} |",
        f"| Workflow success rate | {metrics['workflow_success_rate']:.4f} |",
        f"| Average latency | {metrics['average_latency_ms']:.2f} ms |",
        f"| P50 latency | {metrics['p50_latency_ms']:.2f} ms |",
        f"| P95 latency | {metrics['p95_latency_ms']:.2f} ms |",
        "",
        "## Case results",
        "",
        "| Case | Result | Failed checks | Latency |",
        "| --- | --- | --- | ---: |",
    ]
    for case in metrics["case_results"]:
        result = "PASS" if case["passed"] else "FAIL"
        failed = ", ".join(case["failed_checks"]) or "-"
        lines.append(f"| {case['id']} | {result} | {failed} | {case['latency_ms']:.2f} ms |")
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "Use these results only to detect engineering regressions. Publish model-quality "
            "claims only after an anonymized, independently labelled blind evaluation.",
            "",
        ]
    )
    return "\n".join(lines)
