"""Tests for the real agent loop using a scripted model. No network and no model weights needed.

    python -m unittest -v test_agent
"""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from graders import grade
from llm import LLMReply
from loop import AgentResult, run_agent
from metrics import compute_metrics, percentile
from records import REQUIRED_FIELDS, append_record, build_record
from tools import Tool, ToolRegistry, build_registry

CORPUS = Path(__file__).parent / "data" / "notices.json"
TASKS = Path(__file__).parent / "data" / "tasks.json"
NOTICE_TEXT = "Exam form fill-up closes on 5 December 2026."


class ScriptedModel:
    """Returns prepared replies in order and keeps a snapshot of every request it receives."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, messages):
        self.requests.append(deepcopy(messages))  # later changes to the conversation must not alter snapshots
        if not self.replies:
            raise AssertionError("model was called more times than scripted")
        reply = self.replies.pop(0)
        return LLMReply(content=reply if isinstance(reply, str) else json.dumps(reply))


def lookup(notice_id="N-042"):
    return {"type": "tool_call", "tool": "get_notice", "arguments": {"notice_id": notice_id}}


def final(answer="Done.", ids=("N-042",), date="2026-12-05"):
    return {"type": "final", "answer": answer, "notice_ids": list(ids), "date": date}


def fake_registry(handler):
    tool = Tool(
        name="get_notice",
        description="fake lookup",
        parameters={"notice_id": {"type": "string", "required": True, "description": "id"}},
        returns="{}",
        handler=handler,
    )
    return ToolRegistry([tool])


class LoopTests(unittest.TestCase):
    def test_malformed_reply_never_runs_handler(self):
        executions = []
        registry = fake_registry(lambda **kw: executions.append(kw) or {"ok": True})
        model = ScriptedModel([{"type": "tool_call", "tool": "get_notice", "arguments": {}}])  # required arg missing

        result = run_agent("q", model, registry, max_steps=5, max_retries=0)

        self.assertEqual(result.status, "malformed_reply")
        self.assertEqual(executions, [])  # handler never ran
        self.assertEqual((result.steps, result.tool_calls), (1, 0))

    def test_tool_exception_is_forwarded_and_agent_recovers(self):
        executions = []

        def flaky(**kwargs):
            executions.append(kwargs)
            if len(executions) == 1:
                raise TimeoutError("backend timed out")
            return {"ok": True, "notice": {"id": "N-042", "text": NOTICE_TEXT}}

        model = ScriptedModel([lookup(), lookup(), final()])
        result = run_agent("When does form fill-up close?", model, fake_registry(flaky), max_steps=6)

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.tool_calls, 2)
        self.assertEqual(result.steps, 3)
        self.assertEqual(executions, [{"notice_id": "N-042"}, {"notice_id": "N-042"}])
        # The model must SEE each observation, not just produce the right final answer.
        self.assertIn("timeout", model.requests[1][-1]["content"])
        self.assertIn("call_1", model.requests[1][-1]["content"])
        self.assertIn(NOTICE_TEXT, model.requests[2][-1]["content"])
        self.assertIn("call_2", model.requests[2][-1]["content"])

    def test_step_cap_stops_the_loop(self):
        registry = fake_registry(lambda **kw: {"ok": True, "notice": {"text": NOTICE_TEXT}})
        model = ScriptedModel([lookup(), lookup(), final()])

        result = run_agent("q", model, registry, max_steps=2)

        self.assertEqual(result.status, "step_limit")
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(result.steps, 2)
        self.assertEqual(len(model.replies), 1)  # the final reply was never used
        self.assertIsNone(result.final_answer)

    def test_invalid_reply_is_fed_back_and_agent_self_heals(self):
        registry = fake_registry(lambda **kw: {"ok": True})
        bad = {"type": "final", "answer": "oops", "notice_ids": [], "date": "05/12/2026"}  # wrong date format
        model = ScriptedModel([bad, final()])

        result = run_agent("q", model, registry, max_steps=5, max_retries=2)

        self.assertEqual(result.status, "completed")
        self.assertEqual((result.steps, result.retries), (2, 1))
        feedback = model.requests[1][-1]["content"]
        self.assertTrue(feedback.startswith("ERROR"))
        self.assertIn("YYYY-MM-DD", feedback)
        self.assertEqual(model.requests[1][-2]["role"], "assistant")  # the bad reply is part of the conversation

    def test_retries_run_out(self):
        model = ScriptedModel(["not json", "still not json", "nope", final()])
        result = run_agent("q", model, fake_registry(lambda **kw: {"ok": True}), max_steps=10, max_retries=2)
        self.assertEqual(result.status, "malformed_reply")
        self.assertEqual((result.steps, result.retries), (3, 2))

    def test_unknown_tool_and_code_fences_are_handled(self):
        fenced = "```json\n" + json.dumps(final()) + "\n```"
        model = ScriptedModel([{"type": "tool_call", "tool": "delete_everything", "arguments": {}}, fenced])
        result = run_agent("q", model, fake_registry(lambda **kw: {"ok": True}), max_retries=1)
        self.assertEqual(result.status, "completed")
        self.assertIn("Unknown tool", model.requests[1][-1]["content"])


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.registry = build_registry(CORPUS, "Asia/Dhaka", "2026-12-01T10:00:00+06:00")

    def test_argument_validation(self):
        v = self.registry.validate
        self.assertIsNone(v("search_notices", {"query": "fee"}))
        self.assertIn("missing required", v("search_notices", {}))
        self.assertIn("must be of type string", v("get_notice", {"notice_id": 4}))
        self.assertIn("unexpected argument", v("get_notice", {"notice_id": "N-001", "x": 1}))
        self.assertIn("must be of type integer", v("list_notices", {"limit": True}))
        self.assertIn("between", v("list_notices", {"limit": 500}))
        self.assertIsNone(v("get_current_datetime", {}))

    def test_search_get_list_and_missing(self):
        found = self.registry.execute("search_notices", {"query": "MSSE semester fee Spring 2027"})
        self.assertEqual(found["results"][0]["id"], "N-005")
        self.assertLessEqual(found["count"], 5)

        notice = self.registry.execute("get_notice", {"notice_id": "n-005"})
        self.assertTrue(notice["ok"])
        self.assertIn("15 January 2027", notice["notice"]["text"])

        missing = self.registry.execute("get_notice", {"notice_id": "N-999"})
        self.assertEqual(missing, {"ok": False, "error": {"code": "not_found", "message": missing["error"]["message"]}})

        quizzes = self.registry.execute("list_notices", {"category": "quiz", "program": "MIT", "limit": 5})
        self.assertEqual([r["id"] for r in quizzes["results"]], ["N-024"])
        self.assertFalse(self.registry.execute("list_notices", {"category": "nope"})["ok"])

    def test_current_datetime_uses_fixed_clock(self):
        now = self.registry.execute("get_current_datetime", {})
        self.assertEqual(now["date"], "2026-12-01")
        self.assertEqual(now["weekday"], "Tuesday")

    def test_end_to_end_with_real_tools_and_grader(self):
        task = next(t for t in json.loads(TASKS.read_text())["tasks"] if t["id"] == "T03")
        model = ScriptedModel([
            {"type": "tool_call", "tool": "search_notices", "arguments": {"query": "MSSE Spring 2027 semester fee"}},
            lookup("N-005"),
            final("Pay by 15 January 2027.", ["N-005"], "2027-01-15"),
        ])
        result = run_agent(task["prompt"], model, self.registry, max_steps=6)
        self.assertEqual(result.status, "completed")
        self.assertEqual(grade(task, result), (True, "ok"))


class GraderMetricsRecordTests(unittest.TestCase):
    def _result(self, final_answer, status="completed"):
        return AgentResult(status, final_answer, 1, 0, 0, None, None, 5, [])

    def test_grader_checks_the_right_date_not_just_a_date(self):
        task = {"checks": [{"type": "date", "expected": "2026-12-20"}, {"type": "ids_include", "ids": ["N-004"]}]}
        good = {"answer": "x", "notice_ids": ["N-004"], "date": "2026-12-20"}
        published = dict(good, date="2026-11-20")  # right format, but the publication date
        self.assertEqual(grade(task, self._result(good)), (True, "ok"))
        passed, reason = grade(task, self._result(published))
        self.assertFalse(passed)
        self.assertTrue(reason.startswith("wrong_date"))
        self.assertTrue(grade(task, self._result(None, "step_limit"))[1].startswith("status_step_limit"))

    def test_metrics_follow_the_assignment_definitions(self):
        m = compute_metrics({"a": [True, False, True], "b": [True, True, True], "c": [False, False, False]})
        self.assertAlmostEqual(m["pass_at_k"], 2 / 3)      # a and b have at least one pass
        self.assertAlmostEqual(m["pass_hat_k"], 1 / 3)     # only b passes all trials
        self.assertAlmostEqual(m["per_trial_pass_rate"], 5 / 9)
        self.assertEqual(percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95), 10)

    def test_every_attempt_writes_one_valid_jsonl_line(self):
        registry = fake_registry(lambda **kw: {"ok": True})
        for script in ([lookup(), final()], [{"type": "nope"}]):  # one completed, one malformed attempt
            result = run_agent("q", ScriptedModel(script), registry, max_retries=0)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "runs.jsonl"
                append_record(path, build_record("T00", "run-1", result))
                lines = path.read_text().splitlines()
            self.assertEqual(len(lines), 1)
            record = json.loads(lines[0])
            for field in REQUIRED_FIELDS:
                self.assertIn(field, record)
            self.assertEqual(record["tokens"], {"input": None, "output": None})  # no usage reported -> null
            self.assertIsNone(record["cost"])
            self.assertEqual(len(record["trace"]), record["steps"])


if __name__ == "__main__":
    unittest.main()
