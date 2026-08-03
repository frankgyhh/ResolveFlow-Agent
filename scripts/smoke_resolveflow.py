import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from core import settings  # noqa: E402

SERVICE_URL = "http://127.0.0.1:8080"


def auth_headers() -> dict[str, str]:
    if settings.AUTH_SECRET is None:
        return {}
    return {"Authorization": f"Bearer {settings.AUTH_SECRET.get_secret_value()}"}


def wait_until_ready(client: httpx.Client, service_url: str) -> dict:
    for _ in range(60):
        try:
            response = client.get(f"{service_url}/info")
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError:
            time.sleep(0.5)
    raise RuntimeError("ResolveFlow service did not become ready within 30 seconds")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--external",
        action="store_true",
        help="Test an already-running service instead of starting a local process.",
    )
    args = parser.parse_args()

    service: subprocess.Popen[bytes] | None = None
    if not args.external:
        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        service = subprocess.Popen(
            [sys.executable, "src/run_service.py"],
            cwd=PROJECT_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    try:
        with httpx.Client(timeout=15, headers=auth_headers()) as client:
            info = wait_until_ready(client, SERVICE_URL)
            response = client.post(
                f"{SERVICE_URL}/resolveflow-agent/invoke",
                json={
                    "message": "我的专业版已经扣款，但账号仍然显示免费版。",
                    "user_id": "demo-customer",
                },
            )
            response.raise_for_status()
            message = response.json()

        agent_ids = {agent["key"] for agent in info["agents"]}
        assert info["default_agent"] == "resolveflow-agent"
        assert "resolveflow-agent" in agent_ids
        assert message["type"] == "ai"
        assert "参考依据" in message["content"]
        assert "docs.resolveflow.local" in message["content"]
        print(
            json.dumps(
                {
                    "default_agent": info["default_agent"],
                    "agent_registered": True,
                    "response_type": message["type"],
                    "grounded_billing_response_verified": True,
                },
                ensure_ascii=False,
            )
        )
    finally:
        if service is not None:
            service.terminate()
            try:
                service.wait(timeout=10)
            except subprocess.TimeoutExpired:
                service.kill()
                service.wait(timeout=5)


if __name__ == "__main__":
    main()
