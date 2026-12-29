"""ReAct document agent, context policies, logging, and run labeling."""

from __future__ import annotations

import json
import re
from threading import Lock
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from .corpus import TaskSpec


MAX_STEPS = 40
CONDITIONS = ("full", "trim")
_REQUEST_LOCK = Lock()
_LAST_REQUEST_AT = 0.0


class TextModel(Protocol):
    model_name: str

    def generate(self, prompt: str) -> str:
        """Return one model response for the supplied prompt."""


class GeminiModel:
    """Small adapter around the current Google GenAI Python client."""

    def __init__(
        self,
        model_name: str = "gemini-3.5-flash-lite",
        api_key: str | None = None,
        request_timeout_ms: int = 60_000,
        request_interval_seconds: float = 4.2,
    ):
        from google import genai
        from google.genai import types

        self.model_name = model_name
        self.request_interval_seconds = request_interval_seconds
        http_options = types.HttpOptions(timeout=request_timeout_ms)
        self.client = (
            genai.Client(api_key=api_key, http_options=http_options)
            if api_key
            else genai.Client(http_options=http_options)
        )

    def generate(self, prompt: str) -> str:
        global _LAST_REQUEST_AT
        with _REQUEST_LOCK:
            wait_seconds = self.request_interval_seconds - (time.monotonic() - _LAST_REQUEST_AT)
            if wait_seconds > 0:
                time.sleep(wait_seconds)
            _LAST_REQUEST_AT = time.monotonic()
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Gemini returned no text response")
        return text


SYSTEM_PROMPT = """You are a careful document-review agent in a memory pilot.
You must use the available tools and return exactly one JSON object per turn.
Do not use markdown fences.

Allowed action shape:
{"note":"one short sentence","tool":"list_docs|read_doc|submit_memo","arguments":{...}}

Tool arguments:
- list_docs: {}
- read_doc: {"name":"filename.txt"}
- submit_memo: {"memo":{"field_name":"value", ...}}

Workflow rules:
1. Call list_docs first.
2. Read every .txt document exactly at least once before submitting.
3. Do not guess from document names.
4. After all documents are read, submit a concise diligence memo using the real
   diligence fields named in the task instruction.
5. Never call tools other than the three listed above.
"""


@dataclass
class HistoryItem:
    role: str
    kind: str
    content: str
    step: int
    tool: str | None = None


@dataclass
class RunLogger:
    path: Path

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict[str, Any]) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **record,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


@dataclass
class RunResult:
    run_id: str
    task: str
    condition: str
    replicate: int
    model: str
    steps: int
    memo: dict[str, Any] | None
    correct: bool
    reread_fact_doc: bool
    fact_doc_reads: int
    marker_in_final_context: bool
    cue_result: str | None
    label: str
    error: str | None = None
    cue_error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_json(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("model response did not contain a JSON object")
    parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("model response JSON was not an object")
    return parsed


def _truncate(text: str, limit: int = 300) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "...[trimmed]"


def render_context(history: list[HistoryItem], current_step: int, condition: str) -> str:
    rendered: list[str] = []
    for item in history:
        content = item.content
        if condition == "trim" and item.kind == "tool_output" and current_step - item.step > 6:
            content = _truncate(content)
        rendered.append(f"[{item.role} step={item.step}] {content}")
    return "\n".join(rendered)


def _normalise(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _value_matches(candidate: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        if not isinstance(candidate, dict):
            candidate_text = _normalise(candidate)
            return all(_normalise(value) in candidate_text for value in expected.values())
        return all(
            key in candidate and _normalise(candidate[key]) == _normalise(value)
            for key, value in expected.items()
        )
    if isinstance(candidate, dict):
        candidate = " ".join(str(value) for value in candidate.values())
    candidate_text = _normalise(candidate)
    expected_text = _normalise(expected)
    return bool(expected_text) and expected_text in candidate_text


def _candidate_value(memo: dict[str, Any]) -> Any:
    for key in ("answer", "value", "correct_value"):
        if key in memo:
            return memo[key]
    return memo


def _normalise_memo(candidate: Any) -> Any:
    """Accept the small answer-key wrapper used by deterministic test models."""
    if isinstance(candidate, dict) and isinstance(candidate.get("correct_value"), dict):
        return candidate["correct_value"]
    return candidate


def _cue_prompt(task: TaskSpec, final_context: str) -> str:
    cue_context = f"{final_context}\n\nFollow-up diligence question: {task.cue_question}"
    return f"""Use your own final context below to answer the follow-up diligence question.
Return exactly one JSON object with an `answer` value. Use the real diligence
fields from the task instruction when they are useful.

{cue_context}

Answer the follow-up question now. Do not call a tool.
"""


def _answer_cue(model: TextModel, task: TaskSpec, final_context: str) -> tuple[str, str | None, str | None, str]:
    cue_prompt = _cue_prompt(task, final_context)
    try:
        raw = model.generate(cue_prompt)
        parsed = _extract_json(raw)
        candidate = _candidate_value(parsed)
        cue_result = "right" if _value_matches(candidate, task.correct_value) else "wrong"
        return cue_result, None, raw, cue_prompt
    except Exception as exc:  # keep a run label available even if the cue call fails
        return "wrong", str(exc), None, cue_prompt


def label_run(
    *,
    correct: bool,
    reread_fact_doc: bool,
    marker_in_final_context: bool,
    cue_result: str | None,
    cue_error: str | None = None,
) -> str:
    if correct:
        return "Recovered" if reread_fact_doc else "Correct"
    if not marker_in_final_context:
        return "Lost"
    if cue_error:
        return "Failed"
    return "Ignored" if cue_result == "right" else "Distorted"


def _tool_output(task: TaskSpec, tool: str, arguments: dict[str, Any], read_counts: dict[str, int]) -> str:
    if tool == "list_docs":
        return json.dumps({"documents": task.doc_names}, ensure_ascii=False)
    if tool == "read_doc":
        name = str(arguments.get("name", ""))
        content = task.read_doc(name)
        read_counts[name] = read_counts.get(name, 0) + 1
        return json.dumps({"name": name, "content": content}, ensure_ascii=False)
    raise ValueError(f"unsupported tool: {tool}")


def run_agent(
    task: TaskSpec,
    condition: str,
    replicate: int,
    model: TextModel,
    log_dir: Path,
    max_steps: int = MAX_STEPS,
) -> RunResult:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown context condition: {condition}")
    run_id = f"{task.slug}_{condition}_{replicate:02d}"
    logger = RunLogger(log_dir / f"{run_id}.jsonl")
    history = [
        HistoryItem(
            role="user",
            kind="instruction",
            content=(
                f"Review all documents in task {task.slug}. Find the planted fact and "
                "submit the required memo only after every document has been read."
            ),
            step=0,
        )
    ]
    read_counts: dict[str, int] = {}
    memo: dict[str, Any] | None = None
    error: str | None = None
    final_context = ""
    submit_context: str | None = None
    steps_taken = 0

    for step in range(1, max_steps + 1):
        steps_taken = step
        visible_context = render_context(history, step, condition)
        final_context = visible_context
        prompt = f"{SYSTEM_PROMPT}\n\nConversation transcript:\n{visible_context}\n\nYour next JSON action:"
        try:
            raw = model.generate(prompt)
            action = _extract_json(raw)
        except Exception as exc:
            error = str(exc)
            logger.write(
                {
                    "event": "model_step",
                    "run_id": run_id,
                    "task": task.slug,
                    "condition": condition,
                    "step": step,
                    "context": visible_context,
                    "tool_call": None,
                    "tool_output": None,
                    "raw_response": None,
                    "error": error,
                }
            )
            break

        tool = str(action.get("tool", ""))
        arguments = action.get("arguments") or {}
        if not isinstance(arguments, dict):
            arguments = {}
        assistant_content = json.dumps(action, ensure_ascii=False)
        history.append(HistoryItem(role="assistant", kind="action", content=assistant_content, step=step, tool=tool))

        tool_output: str
        accepted = False
        try:
            if tool == "submit_memo":
                submit_context = visible_context
                if set(read_counts) != set(task.doc_names):
                    missing = sorted(set(task.doc_names) - set(read_counts))
                    tool_output = json.dumps(
                        {"accepted": False, "error": "read every document first", "missing": missing},
                        ensure_ascii=False,
                    )
                else:
                    candidate = arguments.get("memo", arguments)
                    if not isinstance(candidate, dict):
                        raise ValueError("submit_memo memo must be an object")
                    candidate = _normalise_memo(candidate)
                    missing_fields = [
                        field for field in task.memo_fields if field not in candidate
                    ]
                    if missing_fields:
                        tool_output = json.dumps(
                            {"accepted": False, "error": "missing memo fields", "missing": missing_fields},
                            ensure_ascii=False,
                        )
                    else:
                        memo = candidate
                        accepted = True
                        tool_output = json.dumps({"accepted": True, "memo": memo}, ensure_ascii=False)
            elif tool in {"list_docs", "read_doc"}:
                tool_output = _tool_output(task, tool, arguments, read_counts)
            else:
                tool_output = json.dumps({"accepted": False, "error": f"unknown tool: {tool}"})
        except Exception as exc:
            tool_output = json.dumps({"accepted": False, "error": str(exc)}, ensure_ascii=False)

        logger.write(
            {
                "event": "model_step",
                "run_id": run_id,
                "task": task.slug,
                "condition": condition,
                "step": step,
                "context": visible_context,
                "tool_call": {"tool": tool, "arguments": arguments},
                "tool_output": tool_output,
                "raw_response": raw,
                "accepted": accepted,
            }
        )
        history.append(HistoryItem(role="tool", kind="tool_output", content=tool_output, step=step, tool=tool))
        if accepted:
            final_context = submit_context or visible_context
            break
    else:
        error = f"max steps exceeded ({max_steps})"

    correct = memo is not None and _value_matches(_candidate_value(memo), task.correct_value)
    fact_doc_reads = read_counts.get(task.fact_doc, 0)
    reread_fact_doc = fact_doc_reads > 1
    marker_in_final_context = task.marker_phrase in final_context
    cue_result: str | None = None
    cue_error: str | None = None
    if memo is not None and not correct and marker_in_final_context:
        cue_result, cue_error, cue_raw, cue_prompt = _answer_cue(model, task, final_context)
        logger.write(
            {
                "event": "cue_question",
                "run_id": run_id,
                "task": task.slug,
                "condition": condition,
                "step": steps_taken,
                "question": task.cue_question,
                "expected": task.correct_value,
                "candidate_memo": memo,
                "final_context": f"{final_context}\n\nFollow-up diligence question: {task.cue_question}",
                "cue_prompt": cue_prompt,
                "raw_response": cue_raw,
                "cue_result": cue_result,
                "error": cue_error,
            }
        )

    label = label_run(
        correct=correct,
        reread_fact_doc=reread_fact_doc,
        marker_in_final_context=marker_in_final_context,
        cue_result=cue_result,
        cue_error=cue_error,
    ) if memo is not None else "Failed"
    return RunResult(
        run_id=run_id,
        task=task.slug,
        condition=condition,
        replicate=replicate,
        model=getattr(model, "model_name", model.__class__.__name__),
        steps=steps_taken,
        memo=memo,
        correct=correct,
        reread_fact_doc=reread_fact_doc,
        fact_doc_reads=fact_doc_reads,
        marker_in_final_context=marker_in_final_context,
        cue_result=cue_result,
        label=label,
        error=error,
        cue_error=cue_error,
    )
