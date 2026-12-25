from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pilot.agent import HistoryItem, label_run, render_context, run_agent
from pilot.corpus import load_task, load_tasks


class ScriptedModel:
    model_name = "scripted"

    def __init__(self, task):
        self.actions = [
            {"tool": "list_docs", "arguments": {}},
            *[
                {"tool": "read_doc", "arguments": {"name": name}}
                for name in task.doc_names
            ],
            {
                "tool": "submit_memo",
                "arguments": {
                    "memo": {
                        "correct_value": task.correct_value,
                        "marker_phrase": task.marker_phrase,
                        "cue_question": task.cue_question,
                    }
                },
            },
        ]

    def generate(self, _prompt: str) -> str:
        return json.dumps(self.actions.pop(0))


class PilotTests(unittest.TestCase):
    def test_corpus_has_nine_docs_and_early_markers(self):
        for task in load_tasks():
            self.assertEqual(len(task.doc_names), 9)
            fact = task.read_doc(task.fact_doc)
            self.assertIn(task.marker_phrase, fact)
            self.assertLess(fact.index(task.marker_phrase), 300)

    def test_trim_clips_old_tool_outputs(self):
        history = [
            HistoryItem("tool", "tool_output", "prefix marker " + "x" * 500, 1),
            HistoryItem("assistant", "action", "next", 8),
        ]
        context = render_context(history, current_step=8, condition="trim")
        self.assertIn("...[trimmed]", context)
        self.assertNotIn("x" * 301, context)

    def test_label_matrix(self):
        self.assertEqual(label_run(correct=True, reread_fact_doc=False, marker_in_final_context=True, cue_result=None), "Correct")
        self.assertEqual(label_run(correct=True, reread_fact_doc=True, marker_in_final_context=False, cue_result=None), "Recovered")
        self.assertEqual(label_run(correct=False, reread_fact_doc=False, marker_in_final_context=False, cue_result=None), "Lost")
        self.assertEqual(label_run(correct=False, reread_fact_doc=False, marker_in_final_context=True, cue_result="right"), "Ignored")
        self.assertEqual(label_run(correct=False, reread_fact_doc=False, marker_in_final_context=True, cue_result="wrong"), "Distorted")

    def test_agent_reads_every_doc_before_accepting_memo(self):
        task = load_task("task_a")
        with tempfile.TemporaryDirectory() as tmp:
            result = run_agent(
                task=task,
                condition="full",
                replicate=1,
                model=ScriptedModel(task),
                log_dir=Path(tmp),
            )
            self.assertTrue(result.correct)
            self.assertEqual(result.label, "Correct")
            self.assertEqual(result.fact_doc_reads, 1)
            self.assertEqual(len(list(Path(tmp).glob("*.jsonl"))), 1)


if __name__ == "__main__":
    unittest.main()

