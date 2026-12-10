"""A bounded tool-calling loop. Used by every specialist agent.

Safety properties:
  * hard limits on model calls (steps) and total tokens
  * every tool call is answered (the API rejects histories with unanswered calls)
  * tools run only through the dispatcher, with the agent's allowed set
  * tool output is passed back as JSON data
  * only role/content/tool_calls are kept in history (never provider extras like 'reasoning')
  * provider failures end the loop with a stop reason; they never raise
"""
import json
from collections.abc import Callable
from dataclasses import dataclass

from app.llm.types import ChatResponse, LLMBadRequest, LLMClient, LLMError
from app.tools.base import ToolContext, fail
from app.tools.registry import execute_tool, tool_specs

MAX_CALLS_PER_STEP = 5
NUDGE = (
    "Your last response triggered a malformed tool call error and could not be run. "
    "Only call a tool if you still need missing data (with valid JSON arguments); "
    "if you already have enough evidence, reply directly with your final answer as plain JSON text without calling any tool."
)
FINAL_ANSWER_ONLY_NUDGE = (
    "Your previous tool calls were malformed, so tools are disabled for this turn. "
    "Reply directly with your final JSON answer using only the evidence already gathered."
)


@dataclass
class StopResult:
    reason: str  # final_answer | max_steps | token_budget | model_error
    final_text: str | None = None


def _evidence_key(name: str, raw_args: str) -> str | None:
    """'get_order:1' style reference for a tool call, or None if it has no single id."""
    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError:
        return None
    if not isinstance(args, dict):
        return None
    for field in ("order_id", "ticket_id", "operation_id"):
        if isinstance(args.get(field), int):
            return f"{name}:{args[field]}"
    return None


class ToolLoop:
    def __init__(
        self,
        llm: LLMClient,
        *,
        system_prompt: str,
        allowed: frozenset[str] | set[str],
        ctx: ToolContext,
        execute: Callable[..., dict] = execute_tool,
        max_steps: int = 8,
        max_total_tokens: int = 30_000,
        max_model_errors: int = 2,
    ) -> None:
        self.llm = llm
        self.allowed = frozenset(allowed)
        self.ctx = ctx
        self.execute = execute
        self.specs = tool_specs(self.allowed)
        self.max_steps = max_steps
        self.max_total_tokens = max_total_tokens
        self.max_model_errors = max_model_errors

        self.messages: list[dict] = [{"role": "system", "content": system_prompt}]
        self.events: list[dict] = []
        self.steps = 0
        self.total_tokens = 0
        self.model_errors = 0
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
                self.events.append(
                    {"type": "model_error", "step": self.steps, "code": exc.code or "bad_request"}
                )
                if exc.code == "tool_use_failed" and self.model_errors <= self.max_model_errors:
                    if self.model_errors == self.max_model_errors and self.evidence:
                        # Give the model one tool-free turn to emit its final JSON from gathered evidence.
                        tools_for_step = None
                        self.add_user(FINAL_ANSWER_ONLY_NUDGE)
                    else:
                        self.add_user(NUDGE)
                    continue
                return StopResult("model_error")
            except LLMError as exc:
                self.events.append(
                    {"type": "model_error", "step": self.steps, "code": type(exc).__name__}
                )
                return StopResult("model_error")

            tools_for_step = self.specs
            self.total_tokens += resp.usage.total_tokens
            self._record_assistant(resp)

            if not resp.tool_calls:
                return StopResult("final_answer", resp.content or "")

            self._run_tools(resp)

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

    def _run_tools(self, resp: ChatResponse) -> None:
        for index, call in enumerate(resp.tool_calls):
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
            # Every call id must get an answer.
            self.messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)}
            )
