"""Pilot orchestration, retry/backoff, and result writers."""

from __future__ import annotations

import csv
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

from .agent import CONDITIONS, GeminiModel, RunResult, TextModel, run_agent
from .corpus import TaskSpec, load_tasks


class RetryingModel:
    """Retry transient model failures with exponential backoff and jitter."""

    def __init__(self, model: TextModel, retries: int = 3, base_seconds: float = 1.0):
        self.model = model
        self.model_name = getattr(model, "model_name", model.__class__.__name__)
        self.retries = retries
        self.base_seconds = base_seconds

    def generate(self, prompt: str) -> str:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                return self.model.generate(prompt)
            except Exception as exc:
                last_error = exc
                if attempt == self.retries:
                    break
                delay = self.base_seconds * (2**attempt) + random.uniform(0, self.base_seconds / 2)
                time.sleep(delay)
        raise RuntimeError(f"model failed after retries: {last_error}")


def write_results(results: list[RunResult], results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "results.csv"
    fieldnames = [
        "run_id", "task", "condition", "replicate", "model", "steps", "correct",
        "reread_fact_doc", "fact_doc_reads", "marker_in_final_context", "cue_result",
        "label", "memo", "error", "cue_error",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = result.as_dict()
            row["memo"] = json.dumps(row["memo"], ensure_ascii=False, sort_keys=True)
            writer.writerow(row)

    summary_path = results_dir / "summary.md"
    by_condition: dict[str, Counter[str]] = defaultdict(Counter)
    by_task: dict[str, Counter[str]] = defaultdict(Counter)
    for result in results:
        by_condition[result.condition][result.label] += 1
        by_task[result.task][result.label] += 1
    labels = ["Correct", "Recovered", "Lost", "Ignored", "Distorted", "Failed"]
    lines = [
        "# Silent Forgetting pilot summary",
        "",
        f"Runs: {len(results)}",
        "",
        "## Overall labels",
        "",
        "| Label | Count |",
        "| --- | ---: |",
    ]
    overall = Counter(result.label for result in results)
    lines.extend(f"| {label} | {overall[label]} |" for label in labels)
    lines.extend([
        "", "## By context condition", "",
        "| Condition | " + " | ".join(labels) + " |",
        "| --- | " + " | ".join("---:" for _ in labels) + " |",
    ])
    for condition in CONDITIONS:
        lines.append("| " + condition + " | " + " | ".join(str(by_condition[condition][label]) for label in labels) + " |")
    lines.extend([
        "", "## By task", "",
        "| Task | " + " | ".join(labels) + " |",
        "| --- | " + " | ".join("---:" for _ in labels) + " |",
    ])
    for task in sorted(by_task):
        lines.append("| " + task + " | " + " | ".join(str(by_task[task][label]) for label in labels) + " |")
    lines.extend([
        "",
        "Labels are assigned from the accepted memo, whether the fact document was reread, "
        "the marker phrase's presence in the final visible context, and the cue-question judge.",
        "",
    ])
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def run_pilot(
    *,
    model_factory: Callable[[TaskSpec, str, int], TextModel],
    tasks: list[TaskSpec] | None = None,
    conditions: tuple[str, ...] = CONDITIONS,
    runs_per_condition: int = 5,
    log_dir: Path = Path("logs"),
    results_dir: Path = Path("results"),
    between_runs_seconds: float = 0.0,
    max_steps: int = 40,
) -> list[RunResult]:
    results: list[RunResult] = []
    for task in tasks or load_tasks():
        for condition in conditions:
            for replicate in range(1, runs_per_condition + 1):
                model = model_factory(task, condition, replicate)
                results.append(
                    run_agent(
                        task=task,
                        condition=condition,
                        replicate=replicate,
                        model=model,
                        log_dir=log_dir,
                        max_steps=max_steps,
                    )
                )
                if between_runs_seconds:
                    time.sleep(between_runs_seconds)
    write_results(results, results_dir)
    return results


def gemini_factory(
    model_name: str,
    retries: int,
    backoff_base: float,
    request_timeout_ms: int = 60_000,
    request_interval_seconds: float = 4.2,
) -> Callable[[TaskSpec, str, int], TextModel]:
    def factory(_task: TaskSpec, _condition: str, _replicate: int) -> TextModel:
        return RetryingModel(
            GeminiModel(
                model_name=model_name,
                request_timeout_ms=request_timeout_ms,
                request_interval_seconds=request_interval_seconds,
            ),
            retries=retries,
            base_seconds=backoff_base,
        )

    return factory
