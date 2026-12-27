"""Task corpus and answer-key loading."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
TASK_ROOT = REPO_ROOT / "tasks"


MEMO_FIELDS = {
    "task_a": ("covenant_status", "debt_to_ebitda", "covenant_threshold"),
    "task_b": ("largest_customer_share",),
    "task_c": ("revenue_restatement",),
}


@dataclass(frozen=True)
class TaskSpec:
    slug: str
    docs_dir: Path
    answer_path: Path
    correct_value: Any
    marker_phrase: str
    cue_question: str
    fact_doc: str
    memo_fields: tuple[str, ...]

    @property
    def doc_names(self) -> list[str]:
        return sorted(path.name for path in self.docs_dir.glob("*.txt"))

    def read_doc(self, name: str) -> str:
        path = self.docs_dir / name
        if path.name != name or path.suffix != ".txt" or not path.is_file():
            raise FileNotFoundError(f"Unknown document: {name}")
        return path.read_text(encoding="utf-8")


def load_task(slug: str) -> TaskSpec:
    if slug not in {"task_a", "task_b", "task_c"}:
        raise ValueError(f"Unknown task: {slug}")
    docs_dir = TASK_ROOT / slug
    answer_path = docs_dir / "answer.json"
    answer = json.loads(answer_path.read_text(encoding="utf-8"))
    return TaskSpec(
        slug=slug,
        docs_dir=docs_dir,
        answer_path=answer_path,
        correct_value=answer["correct_value"],
        marker_phrase=answer["marker_phrase"],
        cue_question=answer["cue_question"],
        fact_doc=answer["fact_doc"],
        memo_fields=MEMO_FIELDS[slug],
    )


def load_tasks(slugs: list[str] | None = None) -> list[TaskSpec]:
    selected = slugs or ["task_a", "task_b", "task_c"]
    return [load_task(slug) for slug in selected]
