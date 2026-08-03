import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from core import settings  # noqa: E402

DEFAULT_SERVICE_URL = "http://127.0.0.1:8080"
AGENT_ID = "resolveflow-agent"
MODEL = "deepseek-v4-flash"


def auth_headers() -> dict[str, str]:
    if settings.AUTH_SECRET is None:
        return {}
    return {"Authorization": f"Bearer {settings.AUTH_SECRET.get_secret_value()}"}


def invoke(client: httpx.Client, service_url: str, payload: dict) -> dict:
    response = client.post(f"{service_url}/{AGENT_ID}/invoke", json=payload)
    response.raise_for_status()
    return response.json()


def ticket_by_thread(client: httpx.Client, service_url: str, thread_id: str) -> dict:
    response = client.get(f"{service_url}/resolveflow/threads/{thread_id}/ticket")
    response.raise_for_status()
    return response.json()


def decide_approval(
    client: httpx.Client,
    service_url: str,
    ticket_id: str,
    *,
    approved: bool,
    note: str,
) -> dict:
    response = client.post(
        f"{service_url}/resolveflow/tickets/{ticket_id}/approval",
        json={
            "approved": approved,
            "reviewer_id": "online-e2e-reviewer",
            "reviewer_role": "reviewer",
            "note": note,
        },
    )
    response.raise_for_status()
    return response.json()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the opt-in online DeepSeek and approval E2E checks."
    )
    parser.add_argument("--service-url", default=DEFAULT_SERVICE_URL)
    parser.add_argument(
        "--confirm-api-cost",
        action="store_true",
        help="Required acknowledgement that this check makes two DeepSeek model calls.",
    )
    args = parser.parse_args()
    if not args.confirm_api_cost:
        parser.error("--confirm-api-cost is required; this check makes two DeepSeek model calls")

    service_url = args.service_url.rstrip("/")
    with httpx.Client(timeout=120, headers=auth_headers()) as client:
        info = client.get(f"{service_url}/info")
        info.raise_for_status()
        assert info.json()["default_agent"] == AGENT_ID

        billing = invoke(
            client,
            service_url,
            {
                "message": "专业版已经扣款，但权益仍未生效，请帮我核对。",
                "model": MODEL,
                "user_id": "demo-customer",
                "thread_id": f"online-triage-{uuid4()}",
                "agent_config": {
                    "triage_mode": "deepseek",
                    "generation_mode": "template",
                },
            },
        )
        assert "docs.resolveflow.local/billing/subscription-sync" in billing["content"]

        approval_thread = f"online-refund-{uuid4()}"
        refund_base = {
            "model": MODEL,
            "user_id": "demo-customer",
            "thread_id": approval_thread,
            "agent_config": {
                "triage_mode": "rule",
                "generation_mode": "deepseek",
            },
        }
        approval = invoke(
            client,
            service_url,
            refund_base
            | {"message": ("订单 order-demo-2001 已确认重复扣费两次，每笔199元，我申请退款。")},
        )
        assert approval["interrupt"]["type"] == "refund_approval"
        assert "批准或拒绝" in approval["content"]
        approval_ticket = ticket_by_thread(client, service_url, approval_thread)
        approved_refund = decide_approval(
            client,
            service_url,
            approval_ticket["ticket_id"],
            approved=True,
            note="订单号、两笔支付流水和退款金额核验通过",
        )
        assert "docs.resolveflow.local/billing/duplicate-charge" in approved_refund["content"]

        rejection_thread = f"online-rejection-{uuid4()}"
        rejection_base = {
            "model": MODEL,
            "user_id": "demo-customer",
            "thread_id": rejection_thread,
            "agent_config": {
                "triage_mode": "rule",
                "generation_mode": "template",
            },
        }
        invoke(
            client,
            service_url,
            rejection_base
            | {"message": "订单 order-demo-2001 重复扣费，我明确申请退款。"},
        )
        rejection_ticket = ticket_by_thread(client, service_url, rejection_thread)
        rejected_refund = decide_approval(
            client,
            service_url,
            rejection_ticket["ticket_id"],
            approved=False,
            note="支付流水未发现重复扣款",
        )
        assert "没有执行任何资金操作" in rejected_refund["content"]

    print(
        json.dumps(
            {
                "deepseek_triage_verified": True,
                "deepseek_grounded_generation_verified": True,
                "approved_refund_verified": True,
                "rejected_refund_verified": True,
                "deepseek_model_calls": 2,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
