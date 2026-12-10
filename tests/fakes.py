"""Test doubles.

HashingEmbedder is NOT semantic: it only matches shared words. It lets us test ingestion,
filtering and ranking plumbing without downloading a model.

ScriptedLLM replays prepared model replies, so the agent loop can be tested with no network.
"""
import copy
import hashlib
import json
import math
import re
from collections.abc import Sequence

from app.llm.types import ChatResponse, ToolCall, Usage


class HashingEmbedder:
    def __init__(self, dim: int = 384, model_name: str = "hashing-test-embedder") -> None:
        self.dim = dim
        self.model_name = model_name

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            out.append([x / norm for x in vec])
        return out


def say(content: str, tokens: int = 100) -> ChatResponse:
    """A model reply with plain text (a final answer)."""
    return ChatResponse(content=content, usage=Usage(total_tokens=tokens), finish_reason="stop")


def call(name: str, args, call_id: str | None = None) -> ToolCall:
    raw = args if isinstance(args, str) else json.dumps(args)
    return ToolCall(id=call_id or f"call_{name}", name=name, arguments=raw)


def use(*calls: ToolCall, tokens: int = 100) -> ChatResponse:
    """A model reply that requests one or more tool calls."""
    return ChatResponse(
        content=None, tool_calls=tuple(calls), usage=Usage(total_tokens=tokens),
        finish_reason="tool_calls",
    )


class ScriptedLLM:
    """Pops one prepared reply per chat() call. An Exception in the script is raised."""

    def __init__(self, script: list) -> None:
        self.script = list(script)
        self.calls: list[dict] = []

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResponse:
        self.calls.append({"messages": copy.deepcopy(messages), "tools": tools})
        if not self.script:
            raise AssertionError("ScriptedLLM ran out of replies: the loop called the model too often")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item