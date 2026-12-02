# IIT Notice Agent

A small tool-calling agent that answers questions about official notices of the **Institute of Information Technology (IIT), University of Dhaka**, for the BSSE, MSSE and MIT programs. Notices (quizzes, midterms, finals, fees, admission, thesis, registration, events, holidays) live in `data/notices.json` and the agent answers only from them.

Built for *Agentic Software Engineering, Lecture-03 assignment*: a three-tool agent loop (plus `get_current_datetime`), run records, scripted-model tests, and a 20-task evaluation on a local model.

## Setup

Requires Python 3.10+ and [Ollama](https://ollama.com).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

ollama pull qwen2.5:3b             # or any other model, see MODEL_NAME below
cp .env.example .env               # a ready .env is already included; edit it to change settings
```

All settings are in `.env` (documented in `.env.example`). The model is `MODEL_NAME=qwen2.5:3b`; change that one line to use another Ollama model.

## Commands

```bash
python main.py                                   # interactive chat
python main.py "When is the MSSE fee deadline?" --trace   # one question, show tool calls

python -m unittest -v test_agent                 # tests (scripted model, no network, no weights)

python evaluate.py                               # 20 tasks x 3 fresh trials = 60 attempts on the local model
```

Chat runs are logged to `results/chat_runs.jsonl`. Each evaluation writes to `results/eval_<timestamp>/`: `runs.jsonl` (60 records), `summary.md`, `summary.json`, `system_prompt.txt`.

## Project layout

| File | Purpose |
|---|---|
| `loop.py` | The agent loop (`run_agent`) |
| `tools.py` | Tool registry, argument validation, the four tools |
| `schemas.py` | Parses and validates the model's reply |
| `prompts.py` | System prompt (tool contracts are generated from the registry) |
| `llm.py` | Injectable model interface: `OllamaClient`, `LLMReply`, `ModelError` |
| `records.py` | Run records and JSONL writing |
| `graders.py`, `metrics.py`, `evaluate.py` | Code graders, pass@k / pass^k, evaluation runner |
| `config.py`, `corpus.py`, `main.py` | Settings from `.env`, corpus loader, chat CLI |
| `data/notices.json` | The 50 notices (`corpus_version: iit-notices-2026-12-01`) |
| `data/tasks.json` | 20 tasks with fixture and grader checks |
| `test_agent.py` | Unit tests |

## Tools and contracts

| Tool | Arguments | Result |
|---|---|---|
| `search_notices` | `query: string` (required) | `{"ok": true, "query", "count", "results": [{"id", "title"}]}`, best 5 matches first |
| `get_notice` | `notice_id: string` (required) | `{"ok": true, "notice": {id, title, category, program, audience, published_date, text}}` or `{"ok": false, "error": {"code": "not_found", "message"}}` |
| `list_notices` | `limit: integer` (optional, 1-20, default 10), `category: string` (optional), `program: string` (optional: BSSE, MSSE, MIT, ALL) | `{"ok": true, "count", "total_matches", "results": [{"id", "title"}]}`, newest first. A program filter also includes notices for ALL |
| `get_current_datetime` | none | `{"ok": true, "datetime", "date", "weekday", "timezone"}` (timezone from `TIMEZONE`) |

`program` on `list_notices` is a small extra on top of the suggested `limit` + `category`. Tool arguments are validated (required, unknown, type, range) before any handler runs.

## Model reply schema

The model must reply with exactly one JSON object (Ollama's JSON mode is on):

```json
{"type": "tool_call", "tool": "get_notice", "arguments": {"notice_id": "N-004"}}
{"type": "final", "answer": "...", "notice_ids": ["N-004"], "date": "2026-12-20"}
```

`date` is the single date the question asks about in `YYYY-MM-DD`, or `null` (no such date / not a date question). It makes answers machine-gradable: a correct format with the wrong date (e.g. publication date instead of deadline) fails. The schema and few-shot examples are in the system prompt.

## Loop behaviour

1. Ask the model; validate the reply (JSON, `type`, registered tool, valid arguments, valid final fields).
2. Valid tool call: run it, feed back `OBSERVATION call_id=call_N ...`. A tool exception (e.g. `TimeoutError`) becomes a structured error observation (`{"ok": false, "error": {"code": "timeout", ...}}`) so the agent can retry.
3. Stop immediately on a malformed reply (`malformed_reply`) and record the validation error in the trace. Stop on a valid final answer (`completed`), when `MAX_STEPS` model requests are used (`step_limit`), or when the model backend fails (`model_error`).

`steps` counts every model request, including the request that produces the final answer. A tool retry is recorded as another tool call in the same attempt.

## Run records (JSONL)

Each attempt produces one JSON object with `task_id`, `run_id`, `status`, `final_answer`, `steps`, `tool_calls`, `tokens {input, output}`, `cost`, `wall_clock_ms`, and `trace`. Evaluation also records `trial`, `model`, and `verdict {passed, reason}`. The trace records tool calls and observations, malformed replies and their errors, and final answers in order.

**Token and cost policy:** tokens are summed over all model calls. If any call reports no usage, both token fields are `null` (a partial sum would look exact but be wrong). `cost` = tokens x the per-million prices `INPUT_PRICE_PER_MTOK` / `OUTPUT_PRICE_PER_MTOK` (Class 1 ledger rates); it is `null` when a price is unset or tokens are `null`. A local Ollama model has no price, so cost is `null` by default.

## Tests

`test_agent.py` runs the real loop with a `ScriptedModel` that returns prepared replies and snapshots every request (`deepcopy`). The required tests check that a malformed reply stops the loop before the handler runs, a tool timeout and its successful retry both reach the model, and a two-step cap leaves the final reply unused. Other tests cover argument validation, the real tools, graders, metrics, and JSONL records.

## Evaluation

`python evaluate.py` runs the 20 tasks in `data/tasks.json` three times each (kinds: direct lookup, topic search, multiple dates, absent deadline, missing notice, conflicting notices, current date, list by topic).

- **Fresh trials:** each trial builds a new registry (fresh corpus copy and a fixed clock, `2026-12-01T10:00:00+06:00`) and a new conversation.
- **Hidden answers:** expected results exist only in `tasks.json` checks, never in the prompt.
- **Graders** (`graders.py`) check the expected date in both `date` and the answer text. For single-date questions, the answer text uses ISO format or an English month name with the year and includes only the requested date. Absent-deadline answers must say there is no deadline and set `date` to `null`. Task checks can also verify cited notice IDs and required words. Each trial gets a verdict and a reason.
- **Metrics:** `pass@3` = tasks with at least one pass / 20; `pass^3` = tasks with three passes / 20; per-trial pass rate = passes / 60. The summary also has failure reasons, median and p95 elapsed time (nearest-rank), tokens, cost where available, and statuses.
- **Reproducibility:** `summary.json` records the model, host, temperature, seed, context size, step cap, corpus version and SHA-256, system prompt SHA-256 (full text in `system_prompt.txt`), fixture time, and Python version. Set `TEMPERATURE=0` and a `SEED` to reduce run-to-run variation.

## Notes

- The notices in `data/notices.json` are sample data written for this project. Replace the file with the real notices, keeping the same fields, and update `data/tasks.json` expected answers to match.
- `tzdata` is in `requirements.txt` so time zones work on Windows.
