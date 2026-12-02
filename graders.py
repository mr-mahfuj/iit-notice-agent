"""Code graders. The expected answers live in data/tasks.json and are never shown to the model.

grade(task, result) -> (passed, reason). The reason is "ok" or "<code>: <detail>".
Each task lists `checks`; every check must pass.
"""
from __future__ import annotations

import re

from loop import AgentResult


_MONTHS = {name: number for number, name in enumerate(
    ("January", "February", "March", "April", "May", "June",
     "July", "August", "September", "October", "November", "December"), start=1
)}
_MONTH = "|".join(_MONTHS)
_ORDINAL = r"(?:st|nd|rd|th)?"
_ANSWER_DATE = re.compile(
    rf"\b(?:(?P<iso>\d{{4}}-\d{{2}}-\d{{2}})"
    rf"|(?P<day_first>\d{{1,2}}){_ORDINAL}\s+(?P<month_second>{_MONTH})\s+(?P<year_first>\d{{4}})"
    rf"|(?P<month_first>{_MONTH})\s+(?P<day_second>\d{{1,2}}){_ORDINAL},?\s+(?P<year_second>\d{{4}}))\b",
    re.IGNORECASE,
)
_NO_DEADLINE = re.compile(
    r"\b(?:no (?:specific |fixed |stated )?(?:deadline|due date)"
    r"|(?:does not|doesn't) (?:give|have|include|list|mention|set|specify|state) (?:a |any |the )?(?:deadline|due date)"
    r"|(?:deadline|due date) (?:is |was )?(?:not (?:given|listed|mentioned|set|specified|stated)|unspecified))\b",
    re.IGNORECASE,
)


def _ids(final: dict) -> set[str]:
    return {i.strip().upper() for i in final["notice_ids"]}


def _answer_dates(answer: str) -> set[str]:
    dates = set()
    for match in _ANSWER_DATE.finditer(answer):
        if iso := match["iso"]:
            dates.add(iso)
            continue
        day = int(match["day_first"] or match["day_second"])
        month = _MONTHS[(match["month_first"] or match["month_second"]).title()]
        year = match["year_first"] or match["year_second"]
        dates.add(f"{year}-{month:02d}-{day:02d}")
    return dates


def _date(final: dict, check: dict):
    expected = check["expected"]
    if final["date"] != expected:
        return f"wrong_date: expected {expected}, got {final['date']}"
    dates = _answer_dates(final["answer"])
    if dates != {expected}:
        found = ", ".join(sorted(dates)) or "none"
        return f"answer_date_mismatch: expected only {expected} in the answer, found {found}"


def _no_date(final: dict, check: dict):
    if final["date"] is not None:
        return f"unexpected_date: expected no date, got {final['date']}"


def _no_deadline(final: dict, check: dict):
    failure = _no_date(final, check)
    if failure:
        return failure
    answer = final["answer"].strip()
    if not _NO_DEADLINE.search(answer) and not re.fullmatch(r"no[.!]?", answer, re.IGNORECASE):
        return "answer_missing_text: expected the answer to say there is no deadline"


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
    "no_date": _no_date,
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
