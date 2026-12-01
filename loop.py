"""The agent loop: ask the model, validate its reply, run the tool, feed the result back.

Terminal statuses:
  completed        the model gave a valid final answer
  malformed_reply  the model kept sending invalid replies and the retry budget (max_retries) ran out
  step_limit       max_steps model requests were used without a final answer
  model_error      the model backend could not be reached

Counting rules:
  steps    = model requests (retries after an invalid reply and the final-answer request all count)
  retries  = invalid replies that were sent back to the model with an error message (self-healing)
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Optional

from llm import LLMReply, ModelError
from prompts import build_system_prompt
from schemas import parse_reply
from tools import ToolRegistry

logger = logging.getLogger(__name__)


@dataclass
class AgentResult:
    status: str
    final_answer: Optional[dict]      # {"answer", "notice_ids", "date"} when completed, else None
    steps: int
    tool_calls: int
    retries: int
    input_tokens: Optional[int]       # None if any model call did not report usage
    output_tokens: Optional[int]
    wall_clock_ms: int
    trace: list


def _observation_message(call_id: str, tool: str, observation: dict) -> str:
    return (
        f"OBSERVATION call_id={call_id} tool={tool}\n"
        f"{json.dumps(observation, ensure_ascii=False)}\n"
        "Continue: reply with ONE JSON object (a tool_call or a final answer)."
    )


def _error_message(error: str) -> str:
    return (
        f"ERROR: your last reply was rejected. {error}\n"
        "Reply again with ONE valid JSON object that follows the reply schema."
    )


def _execute_tool(registry: ToolRegistry, tool: str, arguments: dict) -> tuple[dict, int]:
    """Run a tool. An exception becomes a structured error observation so the agent can recover."""
    started = time.perf_counter()
    try:
        observation = registry.execute(tool, arguments)
    except Exception as exc:  # noqa: BLE001 - any tool failure is reported to the model, not raised
        code = "timeout" if isinstance(exc, TimeoutError) else "tool_error"
        observation = {"ok": False, "error": {
            "code": code,
            "message": f"{tool} failed with {type(exc).__name__}: {exc}. You may retry the call.",
        }}
    return observation, round((time.perf_counter() - started) * 1000)


def run_agent(question: str, model, registry: ToolRegistry, max_steps: int = 8, max_retries: int = 2,
              system_prompt: Optional[str] = None) -> AgentResult:
    """Run one attempt. `model` is any callable: model(messages) -> LLMReply (or str)."""
    logger.info("Agent request question=%r", question)
    messages = [
        {"role": "system", "content": system_prompt if system_prompt is not None else build_system_prompt(registry)},
        {"role": "user", "content": question},
    ]
    started = time.perf_counter()
    trace: list = []
    steps = tool_calls = retries = 0
    tokens_in = tokens_out = 0
    usage_known = True
    status = "step_limit"
    final_answer = None

    while steps < max_steps:
        steps += 1
        logger.info("Model request step=%d messages=%r", steps, messages)
        try:
            reply = model(messages)
        except ModelError as exc:
            logger.error("Model error step=%d error=%r", steps, str(exc))
            usage_known = False
            trace.append({"step": steps, "type": "model_error", "error": str(exc)})
            status = "model_error"
            break
        if isinstance(reply, str):
            reply = LLMReply(content=reply)
        logger.info("Model reply step=%d input_tokens=%s output_tokens=%s content=%r",
                    steps, reply.input_tokens, reply.output_tokens, reply.content)
        if reply.input_tokens is None or reply.output_tokens is None:
            usage_known = False
        else:
            tokens_in += reply.input_tokens
            tokens_out += reply.output_tokens

        parsed, error = parse_reply(reply.content, registry)

        if error:  # invalid reply: tell the model what was wrong and ask again, while retries remain
            logger.info("Invalid model reply step=%d error=%r", steps, error)
            trace.append({"step": steps, "type": "invalid_reply", "raw": reply.content[:2000], "error": error})
            if retries >= max_retries:
                status = "malformed_reply"
                break
            retries += 1
            messages.append({"role": "assistant", "content": reply.content})
            messages.append({"role": "user", "content": _error_message(error)})
            continue

        if parsed["type"] == "final":
            final_answer = {k: parsed[k] for k in ("answer", "notice_ids", "date")}
            trace.append({"step": steps, "type": "final", "final_answer": final_answer})
            status = "completed"
            break

        tool_calls += 1
        call_id = f"call_{tool_calls}"
        logger.info("Tool call step=%d call_id=%s tool=%s arguments=%r",
                    steps, call_id, parsed["tool"], parsed["arguments"])
        observation, duration_ms = _execute_tool(registry, parsed["tool"], parsed["arguments"])
        logger.info("Tool result step=%d call_id=%s duration_ms=%d observation=%r",
                    steps, call_id, duration_ms, observation)
        trace.append({
            "step": steps, "type": "tool_call", "call_id": call_id, "tool": parsed["tool"],
            "arguments": parsed["arguments"], "observation": observation, "duration_ms": duration_ms,
        })
        messages.append({"role": "assistant", "content": reply.content})
        messages.append({"role": "user", "content": _observation_message(call_id, parsed["tool"], observation)})

    wall_clock_ms = round((time.perf_counter() - started) * 1000)
    logger.info("Agent finished status=%s steps=%d tool_calls=%d retries=%d duration_ms=%d final_answer=%r",
                status, steps, tool_calls, retries, wall_clock_ms, final_answer)
    return AgentResult(
        status=status,
        final_answer=final_answer,
        steps=steps,
        tool_calls=tool_calls,
        retries=retries,
        input_tokens=tokens_in if usage_known and steps else None,
        output_tokens=tokens_out if usage_known and steps else None,
        wall_clock_ms=wall_clock_ms,
        trace=trace,
    )
