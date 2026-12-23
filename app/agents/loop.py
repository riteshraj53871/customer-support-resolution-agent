
"""A bounded tool-calling loop. Used by every specialist agent.

Safety properties:
  * hard limits on model calls (steps) and total tokens
  * every tool call is answered (the API rejects histories with unanswered calls)
  * tools run only through the dispatcher, with the agent's allowed set
  * tool output is passed back as JSON data
  * only role/content/tool_calls are kept in history (never provider extras like 'reasoning')
  * provider failures end the loop with a stop reason; they never raise

An agent can finish in two ways:
  * by calling its FinalTool (preferred): the arguments ARE the structured answer, validated
    against a schema and checked against real evidence; a bad answer is bounced back as a
    normal tool error and the model may fix it a limited number of times
  * by replying with plain text (fallback), which the agent parses itself
"""
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from app.llm.types import ChatResponse, LLMBadRequest, LLMClient, LLMError
from app.tools.base import ToolContext, fail, ok
from app.tools.registry import execute_tool, tool_specs

MAX_CALLS_PER_STEP = 5
NUDGE = (
    "Your last tool call was malformed and could not be run ({error}). "
    "Call a valid tool with valid JSON arguments, or reply with your final answer."
)
FINAL_ANSWER_ONLY_NUDGE = (
    "Your last tool call was malformed ({error}), so tools are disabled for this turn. "
    "Reply directly with ONLY one JSON object matching the required schema using the evidence already retrieved."
)


def _resolve(node: Any, defs: dict) -> Any:
    """Inline $ref/$defs and drop 'title' noise, so any provider can read the schema."""
    if isinstance(node, dict):
        if "$ref" in node:
            return _resolve(defs[node["$ref"].split("/")[-1]], defs)
        return {k: _resolve(v, defs) for k, v in node.items() if k not in ("title", "$defs")}
    if isinstance(node, list):
        return [_resolve(v, defs) for v in node]
    return node


def schema_for(model: type[BaseModel]) -> dict:
    schema = model.model_json_schema()
    return _resolve(schema, schema.get("$defs", {}))


@dataclass(frozen=True)
class FinalTool:
    """How an agent ends: a tool whose arguments are its structured answer."""

    name: str
    description: str
    args_model: type[BaseModel]
    # Returns a list of problems (empty = accepted). Receives the parsed answer and the
    # evidence gathered from tool calls that SUCCEEDED in this run.
    validate: Callable[[Any, dict[str, dict]], list[str]]

    def spec(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema_for(self.args_model),
            },
        }


@dataclass
class StopResult:
    # final_answer (plain text) | submitted (final tool accepted) | invalid_output
    # | max_steps | token_budget | model_error
    reason: str
    final_text: str | None = None
    final_value: BaseModel | None = None
    problems: list[str] = field(default_factory=list)


def _evidence_key(name: str, raw_args: str) -> str | None:
    """'get_order:1' style reference for a tool call, or None if it has no single id."""
    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError:
        return None
    if not isinstance(args, dict):
        return None
    for field_name in ("order_id", "ticket_id", "operation_id"):
        if isinstance(args.get(field_name), int):
            return f"{name}:{args[field_name]}"
    return None


def _describe(exc: ValidationError) -> str:
    # Field names and messages only. Never echo the values the model sent.
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}" for e in exc.errors()
    )


class ToolLoop:
    def __init__(
        self,
        llm: LLMClient,
        *,
        system_prompt: str,
        allowed: frozenset[str] | set[str],
        ctx: ToolContext,
        execute: Callable[..., dict] = execute_tool,
        final_tool: FinalTool | None = None,
        max_steps: int = 8,
        max_total_tokens: int = 30_000,
        max_model_errors: int = 2,
        max_rejections: int = 2,
        nudge: str = NUDGE,
    ) -> None:
        self.llm = llm
        self.allowed = frozenset(allowed)
        self.ctx = ctx
        self.execute = execute
        self.final_tool = final_tool
        self.specs = tool_specs(self.allowed) + ([final_tool.spec()] if final_tool else [])
        self.max_steps = max_steps
        self.max_total_tokens = max_total_tokens
        self.max_model_errors = max_model_errors
        self.max_rejections = max_rejections
        self.nudge = nudge

        self.messages: list[dict] = [{"role": "system", "content": system_prompt}]
        self.events: list[dict] = []
        self.steps = 0
        self.total_tokens = 0
        self.model_errors = 0
        self.rejections = 0
        self.last_problems: list[str] = []
        self.submitted: BaseModel | None = None
        self.evidence: dict[str, dict] = {}  # 'get_order:1' -> data from SUCCESSFUL calls only

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    # ------------------------------------------------------------------ main loop
    def run(self) -> StopResult:
        tools_for_step: list[dict] | None = self.specs
        while True:
            if self.steps >= self.max_steps:
                return StopResult("max_steps")
            if self.total_tokens >= self.max_total_tokens:
                return StopResult("token_budget")

            self.steps += 1
            try:
                resp = self.llm.chat(self.messages, tools_for_step)
            except LLMBadRequest as exc:
                self.model_errors += 1
                event = {
                    "type": "model_error",
                    "step": self.steps,
                    "code": exc.code or "bad_request",
                    "message": str(exc)[:200],
                }
                if exc.detail:
                    event["detail"] = exc.detail[:600]
                self.events.append(event)
                if exc.code == "tool_use_failed" and self.model_errors <= self.max_model_errors:
                    err_text = str(exc)[:200] or "malformed tool call"
                    if self.model_errors == self.max_model_errors and self.evidence:
                        tools_for_step = None
                        self.add_user(FINAL_ANSWER_ONLY_NUDGE.format(error=err_text))
                    elif "{error}" in self.nudge:
                        self.add_user(self.nudge.format(error=err_text))
                    else:
                        self.add_user(self.nudge)
                    continue
                return StopResult("model_error")
            except LLMError as exc:
                self.events.append(
                    {"type": "model_error", "step": self.steps, "code": type(exc).__name__}
                )
                return StopResult("model_error")

            tools_for_step = self.specs
            self.model_errors = 0  # only CONSECUTIVE malformed replies count against the limit
            self.total_tokens += resp.usage.total_tokens
            self._record_assistant(resp)

            if not resp.tool_calls:
                return StopResult("final_answer", resp.content or "")

            self._run_tools(resp)

            if self.submitted is not None:
                return StopResult("submitted", final_value=self.submitted)
            if self.rejections > self.max_rejections:
                return StopResult("invalid_output", problems=self.last_problems)

    # ------------------------------------------------------------------ internals
    def _record_assistant(self, resp: ChatResponse) -> None:
        message: dict = {"role": "assistant", "content": resp.content}
        if resp.tool_calls:
            message["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in resp.tool_calls
            ]
        self.messages.append(message)
        self.events.append(
            {
                "type": "model",
                "step": self.steps,
                "tool_calls": [c.name for c in resp.tool_calls],
                "tokens": resp.usage.total_tokens,
            }
        )

    def _answer(self, call_id: str, result: dict) -> None:
        # Every call id must get an answer.
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)})

    def _run_tools(self, resp: ChatResponse) -> None:
        final_name = self.final_tool.name if self.final_tool else None
        regular = [c for c in resp.tool_calls if c.name != final_name]
        finals = [c for c in resp.tool_calls if c.name == final_name]

        # Ordinary tools first, so evidence from this very step can support the submission.
        for index, call in enumerate(regular):
            if index >= MAX_CALLS_PER_STEP:
                result = fail(
                    "TOO_MANY_TOOL_CALLS",
                    f"At most {MAX_CALLS_PER_STEP} tool calls per step. Request this one again.",
                    retryable=True,
                )
            else:
                result = self.execute(call.name, call.arguments, self.ctx, allowed=self.allowed)
                if result.get("success"):
                    key = _evidence_key(call.name, call.arguments)
                    if key:
                        self.evidence[key] = result["data"]
                        # The model copies this string instead of building references itself.
                        result = {**result, "evidence_ref": key}
            self.events.append(
                {
                    "type": "tool",
                    "step": self.steps,
                    "name": call.name,
                    "arguments": call.arguments[:200],
                    "success": bool(result.get("success")),
                    "error_code": result.get("error_code"),
                }
            )
            self._answer(call.id, result)

        for index, call in enumerate(finals):
            if index > 0 or self.submitted is not None:
                result = fail("DUPLICATE_SUBMISSION", "Submit exactly once.", retryable=False)
            else:
                result = self._handle_submission(call.arguments)
            self._answer(call.id, result)

    def _handle_submission(self, raw_arguments: str) -> dict:
        final = self.final_tool
        problems: list[str] = []
        value = None
        try:
            payload = json.loads(raw_arguments) if raw_arguments else {}
            if not isinstance(payload, dict):
                raise ValueError("not an object")
        except ValueError:
            problems = ["arguments must be a JSON object"]
        else:
            try:
                value = final.args_model.model_validate(payload)
            except ValidationError as exc:
                problems = [_describe(exc)]
            else:
                problems = final.validate(value, self.evidence)

        self.events.append(
            {"type": "submit", "step": self.steps, "accepted": not problems, "problems": problems}
        )
        if problems:
            self.rejections += 1
            self.last_problems = problems
            valid = ", ".join(sorted(self.evidence)) or "(none yet)"
            return fail(
                "SUBMISSION_REJECTED",
                "; ".join(problems)
                + f". Evidence refs you may cite: {valid}. Fix this and call {final.name} again.",
                retryable=True,
            )
        self.submitted = value
        return ok({"accepted": True})
