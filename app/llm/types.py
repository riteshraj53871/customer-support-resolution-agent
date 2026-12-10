from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON text exactly as the model produced it


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class ChatResponse:
    content: str | None
    tool_calls: tuple[ToolCall, ...] = ()
    usage: Usage = Usage()
    finish_reason: str | None = None


class LLMError(Exception):
    """Base class. Everything the model provider can throw at us is one of these."""


class LLMAuthError(LLMError):
    pass


class LLMRateLimited(LLMError):
    pass


class LLMUnavailable(LLMError):
    pass


class LLMBadRequest(LLMError):
    """HTTP 400. For tool calling, code 'tool_use_failed' means the model wrote a malformed call."""

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


class LLMClient(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResponse: ...
