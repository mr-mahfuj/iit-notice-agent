"""Code graders. The expected answers live in data/tasks.json and are never shown to the model.

grade(task, result) -> (passed, reason). The reason is "ok" or "<code>: <detail>".
Each task lists `checks`; every check must pass.
"""
from __future__ import annotations

from loop import AgentResult


def _ids(final: dict) -> set[str]:
    return {i.strip().upper() for i in final["notice_ids"]}


def _date(final: dict, check: dict):
    if final["date"] != check["expected"]:
        return f"wrong_date: expected {check['expected']}, got {final['date']}"


def _no_deadline(final: dict, check: dict):
    if final["date"] is not None:
        return f"unexpected_date: expected no date, got {final['date']}"


def _ids_include(final: dict, check: dict):
    missing = [i for i in check["ids"] if i not in _ids(final)]
    if missing:
        return f"missing_notice_id: {', '.join(missing)} not cited (cited: {sorted(_ids(final))})"


def _ids_exclude(final: dict, check: dict):
    present = [i for i in check["ids"] if i in _ids(final)]
    if present:
        return f"wrong_notice_id: {', '.join(present)} should not be cited"


def _ids_empty(final: dict, check: dict):
    if _ids(final):
        return f"wrong_notice_id: expected no notice ids, got {sorted(_ids(final))}"


def _answer_contains_all(final: dict, check: dict):
    text = final["answer"].lower()
    missing = [v for v in check["values"] if v.lower() not in text]
    if missing:
        return f"answer_missing_text: {missing}"


def _answer_contains_any(final: dict, check: dict):
    text = final["answer"].lower()
    if not any(v.lower() in text for v in check["values"]):
        return f"answer_missing_text: none of {check['values'][:4]}... found in answer"


CHECKS = {
    "date": _date,
    "no_deadline": _no_deadline,
    "ids_include": _ids_include,
    "ids_exclude": _ids_exclude,
    "ids_empty": _ids_empty,
    "answer_contains_all": _answer_contains_all,
    "answer_contains_any": _answer_contains_any,
}


def grade(task: dict, result: AgentResult) -> tuple[bool, str]:
    if result.status != "completed" or result.final_answer is None:
        return False, f"status_{result.status}: attempt did not produce a final answer"
    for check in task["checks"]:
        failure = CHECKS[check["type"]](result.final_answer, check)
        if failure:
            return False, failure
    return True, "ok"
