"""Recover a complete answer from a reply the provider rejected only because the tool NAME was wrong.

Some models finish by "calling" a tool named 'json' or 'commentary', or a garbled copy of our
final tool's name (for example 'submit_evention_summary'). The provider rejects the call, yet its
arguments are often a perfectly good answer.

This wrapper turns such a rejection into an ordinary call to the REAL final tool, so everything
downstream (schema validation, evidence checks, rejection limits, message history) works
unchanged, and it does not depend on how the agent loop is written.

It never trusts the name. The arguments are accepted only if they pass the final tool's strict
schema. A rejected reply that is not a valid answer is re-raised untouched, so the caller's
normal retry path still runs.
"""
import json
from collections.abc import Callable

from pydantic import BaseModel, ValidationError

from app.llm.types import ChatResponse, LLMBadRequest, LLMClient, ToolCall, Usage


def arguments_from_generation(text: str) -> dict | None:
    """Pull the arguments object out of a rejected call such as {"name": "json", "arguments": {...}},
    optionally wrapped in tags, with the arguments as an object or as a JSON string.
    Returns None if nothing usable is found."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if isinstance(data, dict) and "arguments" in data:
        data = data["arguments"]
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError:
                return None
    return data if isinstance(data, dict) else None


class MislabelRecovery:
    def __init__(
        self,
        inner: LLMClient,
        *,
        final_tool_name: str,
        args_model: type[BaseModel],
        on_recovered: Callable[[], None] | None = None,
    ) -> None:
        self.inner = inner
        self.final_tool_name = final_tool_name
        self.args_model = args_model
        self.on_recovered = on_recovered
        self.recovered = 0  # how many answers were rescued (useful for metrics)

    def __getattr__(self, name: str):
        # Anything else (for example .model) comes from the wrapped client.
        return getattr(self.inner, name)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResponse:
        try:
            return self.inner.chat(messages, tools)
        except LLMBadRequest as exc:
            offered = {t.get("function", {}).get("name") for t in (tools or [])}
            if exc.code != "tool_use_failed" or not exc.generated or self.final_tool_name not in offered:
                raise
            arguments = arguments_from_generation(exc.generated)
            if arguments is None:
                raise
            try:
                self.args_model.model_validate(arguments)
            except ValidationError:
                raise exc from None  # not a valid answer (maybe a garbled read-tool call)

        self.recovered += 1
        if self.on_recovered is not None:
            self.on_recovered()
        return ChatResponse(
            content=None,
            tool_calls=(
                ToolCall(
                    id=f"recovered_{self.recovered}",
                    name=self.final_tool_name,
                    arguments=json.dumps(arguments),
                ),
            ),
            usage=Usage(),  # the provider reports no usage for a rejected call
            finish_reason="tool_calls",
        )
