# Silent Forgetting pilot

> **Status (Dec 2026):** The "Distorted" labels in `results/` are false positives.
> The grader compared cue answers by exact string match; on manual review, every
> "Distorted" answer was actually correct (e.g. "FY2024 revenue restated down $3.2M").
> The pilot therefore shows no forgetting signal yet, and its 9-document tasks are
> too short to produce one. Next: a meaning-based grader and longer tasks.

This pilot measures why an agent fails to use a fact it read earlier. It runs a
small ReAct document agent against three synthetic task folders under `tasks/`.

Each task has nine short documents and an `answer.json` containing the planted
fact, its marker phrase, and a follow-up cue question. The agent can call
`list_docs`, `read_doc`, and `submit_memo`; the controller accepts a memo only
after every document has been read. The `full` condition keeps all tool output
in context, while `trim` clips tool outputs more than six steps old to 300
characters.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env and set GEMINI_API_KEY
```

The default model is `gemini-flash-latest`; set `GEMINI_MODEL` in `.env` to
override it.

## Run

The default is 3 tasks × 2 context conditions × 5 replicates. It writes one
auditable JSONL log per run, `results/results.csv`, and `results/summary.md`.

```bash
python run_pilot.py
```

Run a deterministic smoke test without an API key:

```bash
python run_pilot.py --dry-run --runs-per-condition 1
```

The dry-run adapter is only a local check and does not represent Gemini
behavior.

## Labels

| Evidence | Label |
| --- | --- |
| correct, no fact-document reread | Correct |
| correct, fact document reread | Recovered |
| wrong, marker absent from final context | Lost |
| wrong, marker present and cue answer right | Ignored |
| wrong, marker present and cue answer wrong | Distorted |

Note: the current grader checks the cue answer by exact string match, which produces false Distorted labels. It will be replaced with a meaning-based comparison.

Every model context, raw action, tool call, and tool output is recorded in the
run JSONL log so labels can be audited.
