import argparse
import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from resolveflow.evaluation import (  # noqa: E402
    DEFAULT_EVAL_PATH,
    evaluate_cases,
    render_markdown_report,
)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the offline ResolveFlow baseline.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON path for persisting the evaluation report.",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        help="Optional Markdown path for a human-readable evaluation report.",
    )
    parser.add_argument("--triage-mode", choices=("rule", "deepseek"), default="rule")
    parser.add_argument(
        "--generation-mode", choices=("template", "deepseek"), default="template"
    )
    parser.add_argument("--model", help="Model name used by DeepSeek evaluation modes.")
    parser.add_argument(
        "--confirm-api-cost",
        action="store_true",
        help="Required before a mode that makes real model API calls can run.",
    )
    args = parser.parse_args()

    uses_model_api = args.triage_mode == "deepseek" or args.generation_mode == "deepseek"
    if uses_model_api and not args.confirm_api_cost:
        parser.error("DeepSeek evaluation requires --confirm-api-cost because it makes API calls")

    metrics = await evaluate_cases(
        args.dataset,
        triage_mode=args.triage_mode,
        generation_mode=args.generation_mode,
        model=args.model,
    )
    report = json.dumps(metrics, ensure_ascii=False, indent=2)
    print(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(f"{report}\n", encoding="utf-8")
    if args.markdown_output is not None:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(render_markdown_report(metrics), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
