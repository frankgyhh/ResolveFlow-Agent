import json
import subprocess
import sys
from pathlib import Path

import pytest

from resolveflow.evaluation import evaluate_cases, render_markdown_report


@pytest.mark.asyncio
async def test_offline_baseline_metrics_are_reproducible() -> None:
    metrics = await evaluate_cases()

    assert metrics["cases"] == 13
    assert metrics["triage_accuracy"] == 1.0
    assert metrics["priority_accuracy"] == 1.0
    assert metrics["action_accuracy"] == 1.0
    assert metrics["retrieval_recall_at_3"] == 1.0
    assert metrics["retrieval_top1_accuracy"] == 1.0
    assert metrics["retrieval_mrr"] == 1.0
    assert metrics["field_extraction"] == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "exact_match_accuracy": 1.0,
        "true_positives": 3,
        "false_positives": 0,
        "false_negatives": 0,
    }
    assert metrics["approval_gate"] == {
        "accuracy": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
    }
    assert metrics["evidence_citation_accuracy"] == 1.0
    assert metrics["evidence_citation_cases"] == 11
    assert metrics["workflow_success_rate"] == 1.0
    assert metrics["p95_latency_ms"] >= metrics["p50_latency_ms"]
    assert metrics["p95_latency_ms"] >= metrics["average_latency_ms"]
    assert metrics["category_accuracy"]["technical"] == {"cases": 3, "accuracy": 1.0}
    assert len(metrics["case_results"]) == 13
    assert metrics["failures"] == []

    markdown = render_markdown_report(metrics)
    assert "synthetic regression set" in markdown
    assert "Field extraction F1 | 1.0000" in markdown
    assert "refund-duplicate-charge | PASS" in markdown


@pytest.mark.asyncio
async def test_evaluation_rejects_duplicate_case_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = {
        "id": "duplicate-id",
        "message": "账号登录失败。",
        "expected_category": "account",
        "expected_priority": "normal",
        "expected_action": "lookup_account",
        "expected_document": "kb-account-login-lock",
    }
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda *_args, **_kwargs: json.dumps([case, case]),
    )

    with pytest.raises(ValueError, match="IDs must be unique"):
        await evaluate_cases(Path("duplicate-cases.json"))


def test_deepseek_evaluation_requires_explicit_cost_confirmation() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_resolveflow.py",
            "--triage-mode",
            "deepseek",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "--confirm-api-cost" in result.stderr
