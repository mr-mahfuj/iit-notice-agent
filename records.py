"""Run records: one JSON object per task attempt, appended to a JSONL file.

Reporting policy for tokens and cost
  * tokens.input / tokens.output are the sums over all model calls of the attempt.
    If any call did not report usage (or the model failed), both are null: a partial sum would look exact but be wrong.
  * cost is computed from the per-million-token prices in .env (the Class 1 ledger rates).
    It is null when a price is not configured or tokens are null. A local Ollama model has no price, so cost is null.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Optional

from loop import AgentResult

REQUIRED_FIELDS = (
    "task_id", "run_id", "status", "final_answer", "steps", "tool_calls",
    "tokens", "cost", "wall_clock_ms", "trace",
)


def new_run_id() -> str:
    return f"run-{uuid.uuid4().hex[:12]}"


def estimate_cost(input_tokens: Optional[int], output_tokens: Optional[int],
                  input_price: Optional[float], output_price: Optional[float]) -> Optional[float]:
    if None in (input_tokens, output_tokens, input_price, output_price):
        return None
    return round((input_tokens * input_price + output_tokens * output_price) / 1_000_000, 6)


def build_record(task_id: str, run_id: str, result: AgentResult, input_price: Optional[float] = None,
                 output_price: Optional[float] = None, **extra) -> dict:
    record = {
        "task_id": task_id,
        "run_id": run_id,
        "status": result.status,
        "final_answer": result.final_answer,
        "steps": result.steps,
        "tool_calls": result.tool_calls,
        "retries": result.retries,
        "tokens": {"input": result.input_tokens, "output": result.output_tokens},
        "cost": estimate_cost(result.input_tokens, result.output_tokens, input_price, output_price),
        "wall_clock_ms": result.wall_clock_ms,
        "trace": result.trace,
    }
    record.update(extra)
    return record


def append_record(path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
