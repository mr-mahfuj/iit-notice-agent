"""Parsing and validation of the model's reply.

The model must answer with ONE JSON object, either a tool call or a final answer:

  {"type": "tool_call", "tool": "<name>", "arguments": {...}}
  {"type": "final", "answer": "<text>", "notice_ids": ["N-001"], "date": "YYYY-MM-DD" | null}

parse_reply returns (reply, None) when valid and (None, error_message) when not.
The error message is written for the model: the loop feeds it back so the model can fix its reply.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Optional

from tools import ToolRegistry

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _load_json(raw: str):
    text = _FENCE.sub("", raw.strip()).strip()  # tolerate ```json fences
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:  # tolerate text around the object
            return json.loads(text[start:end + 1])
        raise


def _valid_date(value) -> bool:
    if not isinstance(value, str) or not _ISO_DATE.fullmatch(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def parse_reply(raw: str, registry: ToolRegistry) -> tuple[Optional[dict], Optional[str]]:
    try:
        data = _load_json(raw)
    except json.JSONDecodeError as exc:
        return None, f"Reply is not valid JSON ({exc.msg}). Reply with exactly one JSON object and nothing else."
    if not isinstance(data, dict):
        return None, "Reply must be a single JSON object."

    kind = data.get("type")
    if kind == "tool_call":
        tool = data.get("tool")
        if not registry.has(tool):
            return None, f"Unknown tool {tool!r}. Available tools: {', '.join(registry.names())}."
        arguments = data.get("arguments", {})
        error = registry.validate(tool, arguments)
        if error:
            return None, error
        return {"type": "tool_call", "tool": tool, "arguments": arguments}, None

    if kind == "final":
        problems = []
        answer = data.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            problems.append('"answer" must be a non-empty string')
        ids = data.get("notice_ids")
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            problems.append('"notice_ids" must be a list of strings (use [] if none)')
        if "date" not in data or not (data["date"] is None or _valid_date(data["date"])):
            problems.append('"date" must be null or a valid date string "YYYY-MM-DD"')
        if problems:
            return None, "Invalid final answer: " + "; ".join(problems) + "."
        return {
            "type": "final",
            "answer": answer.strip(),
            "notice_ids": [i.strip().upper() for i in ids],
            "date": data["date"],
        }, None

    return None, 'Field "type" must be either "tool_call" or "final".'
