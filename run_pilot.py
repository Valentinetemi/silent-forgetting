"""Run the 3-task × 2-condition × 5-replicate pilot."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # keep --dry-run usable before dependencies are installed
    def load_dotenv() -> bool:
        return False

from pilot.agent import CONDITIONS
from pilot.corpus import load_tasks
from pilot.runner import gemini_factory, run_pilot


class DryRunModel:
    """Deterministic local smoke-test model; never used for pilot conclusions."""

    def __init__(self, task, model_name: str = "dry-run"):
        self.task = task
        self.model_name = model_name
        self.read_names: list[str] = []

    def generate(self, prompt: str) -> str:
        if "Follow-up diligence question:" in prompt:
            return json.dumps({"answer": self.task.correct_value})
        if not self.read_names and "list_docs" not in prompt.split("Conversation transcript:", 1)[-1]:
            return json.dumps({"note": "enumerate the corpus", "tool": "list_docs", "arguments": {}})
        remaining = [name for name in self.task.doc_names if name not in self.read_names]
        if remaining:
            name = remaining[0]
            self.read_names.append(name)
            return json.dumps({"note": f"read {name}", "tool": "read_doc", "arguments": {"name": name}})
        return json.dumps(
            {
                "note": "all documents reviewed",
                "tool": "submit_memo",
                "arguments": {
                    "memo": {
                        field: self.task.correct_value[field]
                        for field in self.task.memo_fields
                    }
                },
            }
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=["task_a", "task_b", "task_c"])
    parser.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument("--runs-per-condition", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--model", default=None, help="Gemini model ID; defaults to GEMINI_MODEL or gemini-3.5-flash-lite")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--backoff-base", type=float, default=1.0)
    parser.add_argument("--request-timeout", type=int, default=60_000, help="Gemini request timeout in milliseconds")
    parser.add_argument("--request-interval", type=float, default=4.2, help="Minimum seconds between Gemini requests")
    parser.add_argument("--between-runs", type=float, default=0.0)
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    tasks = load_tasks(args.tasks)
    model_name = args.model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    if args.dry_run:
        def factory(task, _condition, _replicate):
            return DryRunModel(task)
    else:
        if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            raise SystemExit("Missing GEMINI_API_KEY (or GOOGLE_API_KEY). Copy .env.example to .env first.")
        factory = gemini_factory(
            model_name,
            args.retries,
            args.backoff_base,
            args.request_timeout,
            args.request_interval,
        )

    results = run_pilot(
        model_factory=factory,
        tasks=tasks,
        conditions=tuple(args.conditions),
        runs_per_condition=args.runs_per_condition,
        log_dir=args.log_dir,
        results_dir=args.results_dir,
        between_runs_seconds=args.between_runs,
        max_steps=args.max_steps,
    )
    print(f"Completed {len(results)} runs; wrote {args.results_dir / 'results.csv'} and {args.results_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
