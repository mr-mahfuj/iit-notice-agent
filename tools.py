"""Tool registry and the four tools the agent can call.

Every tool returns a dict with an "ok" key. Failures the model can recover from
(missing notice, bad category, ...) are returned as {"ok": False, "error": {...}}.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

from corpus import load_corpus

SEARCH_LIMIT = 5
DEFAULT_LIST_LIMIT = 10
MAX_LIST_LIMIT = 20
PROGRAMS = ("BSSE", "MSSE", "MIT", "ALL")

_TYPES = {"string": str, "integer": int}
_STOPWORDS = {
    "a", "an", "the", "of", "for", "to", "in", "on", "and", "or", "is", "are", "was", "be", "by",
    "what", "when", "which", "who", "how", "notice", "notices", "about", "any", "there",
}


class ToolError(Exception):
    """Raise from a tool handler for an expected, recoverable failure."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict  # arg name -> {"type", "required", "description", optional "minimum"/"maximum"}
    returns: str
    handler: Callable[..., dict]


class ToolRegistry:
    def __init__(self, tools: list[Tool]):
        self._tools = {tool.name: tool for tool in tools}

    def has(self, name: Any) -> bool:
        return isinstance(name, str) and name in self._tools

    def names(self) -> list[str]:
        return list(self._tools)

    def describe(self) -> list[dict]:
        """Machine-readable contract of every tool (also embedded in the system prompt)."""
        return [
            {"name": t.name, "description": t.description, "arguments": t.parameters, "returns": t.returns}
            for t in self._tools.values()
        ]

    def validate(self, name: str, arguments: Any) -> Optional[str]:
        """Return an error message for an invalid call, or None if the call is valid."""
        tool = self._tools.get(name)
        if tool is None:
            return f"Unknown tool {name!r}. Available tools: {', '.join(self.names())}."
        if not isinstance(arguments, dict):
            return '"arguments" must be a JSON object.'
        spec = tool.parameters
        problems = [f"unexpected argument {key!r}" for key in arguments if key not in spec]
        for key, param in spec.items():
            value = arguments.get(key)
            if value is None:
                if param.get("required"):
                    problems.append(f"missing required argument {key!r}")
                continue
            is_int = param["type"] == "integer"
            if not isinstance(value, _TYPES[param["type"]]) or (is_int and isinstance(value, bool)):
                problems.append(f"argument {key!r} must be of type {param['type']}")
            elif is_int and not param.get("minimum", value) <= value <= param.get("maximum", value):
                problems.append(f"argument {key!r} must be between {param['minimum']} and {param['maximum']}")
            elif param["type"] == "string" and not value.strip():
                problems.append(f"argument {key!r} must not be empty")
        if problems:
            return f"Invalid arguments for {name}: " + "; ".join(problems) + f". Expected arguments: {json.dumps(spec)}"
        return None

    def execute(self, name: str, arguments: dict) -> dict:
        """Run a tool that has already been validated. May raise (e.g. TimeoutError)."""
        clean = {k: v for k, v in arguments.items() if v is not None}
        return self._tools[name].handler(**clean)


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("zzes"):
        return word[:-3]  # quizzes -> quiz
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _tokens(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS}


def _error(code: str, message: str) -> dict:
    return {"ok": False, "error": {"code": code, "message": message}}


def build_registry(notices_path, timezone: str = "Asia/Dhaka", fixed_now: Optional[str] = None) -> ToolRegistry:
    """Build a fresh registry (and a fresh copy of the corpus) for one attempt.

    fixed_now: optional ISO timestamp so get_current_datetime is reproducible in evaluations.
    """
    notices = load_corpus(notices_path).notices
    by_id = {n["id"]: n for n in notices}
    categories = sorted({n["category"] for n in notices})
    index = {
        n["id"]: (
            _tokens(n["title"]),
            _tokens(" ".join([n["text"], n["category"], n["program"], n["audience"]])),
        )
        for n in notices
    }
    tz = ZoneInfo(timezone)

    def now() -> datetime:
        if fixed_now:
            parsed = datetime.fromisoformat(fixed_now)
            return parsed.astimezone(tz) if parsed.tzinfo else parsed.replace(tzinfo=tz)
        return datetime.now(tz)

    def brief(notice: dict) -> dict:
        return {"id": notice["id"], "title": notice["title"]}

    def search_notices(query: str) -> dict:
        words = _tokens(query)
        if not words:
            return _error("empty_query", "The query has no searchable words. Use keywords such as a program and a topic.")
        scored = []
        for notice in notices:
            title_words, body_words = index[notice["id"]]
            score = 3 * len(words & title_words) + len(words & body_words)
            if score:
                scored.append((-score, notice["id"], notice))
        scored.sort(key=lambda item: item[:2])
        results = [brief(n) for _, _, n in scored[:SEARCH_LIMIT]]
        return {"ok": True, "query": query, "count": len(results), "results": results}

    def get_notice(notice_id: str) -> dict:
        key = notice_id.strip().upper()
        notice = by_id.get(key)
        if notice is None:
            return _error("not_found", f"No notice with id {key}. Use search_notices or list_notices to find valid ids.")
        return {"ok": True, "notice": dict(notice)}

    def list_notices(limit: int = DEFAULT_LIST_LIMIT, category: Optional[str] = None, program: Optional[str] = None) -> dict:
        if category is not None and category.lower() not in categories:
            return _error("invalid_category", f"Unknown category {category!r}. Valid categories: {', '.join(categories)}.")
        if program is not None and program.upper() not in PROGRAMS:
            return _error("invalid_program", f"Unknown program {program!r}. Valid programs: {', '.join(PROGRAMS)}.")
        matches = [
            n for n in notices
            if (category is None or n["category"] == category.lower())
            and (program is None or n["program"] in (program.upper(), "ALL"))
        ]
        matches.sort(key=lambda n: (n["published_date"], n["id"]), reverse=True)  # newest first
        return {"ok": True, "count": min(len(matches), limit), "total_matches": len(matches),
                "results": [brief(n) for n in matches[:limit]]}

    def get_current_datetime() -> dict:
        current = now()
        return {"ok": True, "datetime": current.isoformat(timespec="seconds"), "date": current.date().isoformat(),
                "weekday": current.strftime("%A"), "timezone": timezone}

    return ToolRegistry([
        Tool(
            name="search_notices",
            description="Keyword search over all notices (title, text, category, program). Returns the best matches first.",
            parameters={"query": {"type": "string", "required": True,
                                  "description": "Keywords, e.g. 'MSSE semester fee Spring 2027'."}},
            returns=f'{{"ok": true, "query": str, "count": int, "results": [{{"id": str, "title": str}}]}} (max {SEARCH_LIMIT} results)',
            handler=search_notices,
        ),
        Tool(
            name="get_notice",
            description="Get the full text of one notice by id. Returns a not_found error if the id does not exist.",
            parameters={"notice_id": {"type": "string", "required": True, "description": "Notice id such as 'N-004'."}},
            returns='{"ok": true, "notice": {"id", "title", "category", "program", "audience", "published_date", "text"}} '
                    'or {"ok": false, "error": {"code": "not_found", "message": str}}',
            handler=get_notice,
        ),
        Tool(
            name="list_notices",
            description="List notices (newest first), optionally filtered. A program filter also includes notices for ALL programs.",
            parameters={
                "limit": {"type": "integer", "required": False, "minimum": 1, "maximum": MAX_LIST_LIMIT,
                          "description": f"Max results, default {DEFAULT_LIST_LIMIT}."},
                "category": {"type": "string", "required": False,
                             "description": f"One of: {', '.join(categories)}."},
                "program": {"type": "string", "required": False,
                            "description": f"One of: {', '.join(PROGRAMS)}."},
            },
            returns='{"ok": true, "count": int, "total_matches": int, "results": [{"id": str, "title": str}]}',
            handler=list_notices,
        ),
        Tool(
            name="get_current_datetime",
            description="Get the current date and time. Use it for questions about today, upcoming or passed dates.",
            parameters={},
            returns='{"ok": true, "datetime": ISO-8601 str, "date": "YYYY-MM-DD", "weekday": str, "timezone": str}',
            handler=get_current_datetime,
        ),
    ])
