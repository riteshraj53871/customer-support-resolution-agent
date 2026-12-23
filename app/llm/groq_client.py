"""Thin client for Groq's OpenAI-compatible chat API.

Deliberately small: bounded retries for rate limits / 5xx / timeouts, and every failure
becomes one of our own LLMError types. It never logs request bodies (they contain
customer text) and never logs the API key.
"""
import time
from collections.abc import Callable

import httpx

from app.config import settings
from app.llm.types import (
    ChatResponse,
    LLMAuthError,
    LLMBadRequest,
    LLMError,
    LLMRateLimited,
    LLMUnavailable,
    ToolCall,
    Usage,
)

BASE_URL = "https://api.groq.com/openai/v1"
MAX_WAIT_SECONDS = 20.0


class GroqClient:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str = BASE_URL,
        timeout: float = 60.0,
        max_retries: int = 3,
        max_completion_tokens: int = 3000,
        debug: bool = False,
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model or settings.groq_model
        if not self.model:
            raise LLMError("GROQ_MODEL is empty. Set it in .env.")
        if http is None:
            key = api_key if api_key is not None else settings.groq_api_key
            if not key:
                raise LLMAuthError("GROQ_API_KEY is empty. Set it in .env.")
            http = httpx.Client(
                base_url=base_url, timeout=timeout, headers={"Authorization": f"Bearer {key}"}
            )
        self._http = http
        self._sleep = sleep
        self.max_retries = max_retries
        self.max_completion_tokens = max_completion_tokens
        # debug=True keeps the provider's failed_generation (may contain customer text).
        # Use it only on synthetic data while diagnosing.
        self.debug = debug

    # public
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResponse:
        body: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_completion_tokens": self.max_completion_tokens,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        last: LLMError | None = None
        for attempt in range(self.max_retries + 1):
            delay = min(0.5 * (2**attempt), 8.0)
            try:
                resp = self._http.post("/chat/completions", json=body)
            except httpx.TimeoutException:
                last = LLMUnavailable("The model request timed out.")
            except httpx.TransportError:
                last = LLMUnavailable("Could not reach the model provider.")
            else:
                if resp.status_code == 200:
                    return self._parse(resp)
                code, message, generated = self._error_info(resp)
                if resp.status_code == 429:
                    last = LLMRateLimited(f"Rate limited: {message}")
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after:
                        try:
                            delay = float(retry_after)
                        except ValueError:
                            pass
                elif resp.status_code >= 500:
                    last = LLMUnavailable(f"Provider error HTTP {resp.status_code}")
                elif resp.status_code in (401, 403):
                    raise LLMAuthError(f"The provider rejected the API key (HTTP {resp.status_code}).")
                else:
                    raise LLMBadRequest(
                        message, code, detail=generated if self.debug else None, generated=generated
                    )
            if attempt < self.max_retries:
                self._sleep(min(delay, MAX_WAIT_SECONDS))
        assert last is not None
        raise last

    #helpers
    @staticmethod
    def _error_info(resp: httpx.Response) -> tuple[str | None, str, str | None]:
        try:
            err = resp.json().get("error", {})
            generated = err.get("failed_generation")
            return (
                err.get("code"),
                str(err.get("message", ""))[:300],
                str(generated)[:20000] if generated else None,
            )
        except (ValueError, AttributeError):
            return None, f"HTTP {resp.status_code}", None

    @staticmethod
    def _parse(resp: httpx.Response) -> ChatResponse:
        try:
            data = resp.json()
            choice = data["choices"][0]
            msg = choice["message"]
            calls = tuple(
                ToolCall(
                    id=c["id"],
                    name=c["function"]["name"],
                    arguments=c["function"].get("arguments") or "",
                )
                for c in (msg.get("tool_calls") or [])
            )
            usage = data.get("usage") or {}
            return ChatResponse(
                content=msg.get("content"),
                tool_calls=calls,
                usage=Usage(
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    total_tokens=usage.get("total_tokens", 0),
                ),
                finish_reason=choice.get("finish_reason"),
            )
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("The provider returned an unexpected response shape.") from exc
