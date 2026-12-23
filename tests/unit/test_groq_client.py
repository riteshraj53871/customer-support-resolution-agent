import json

import httpx
import pytest

from app.llm.groq_client import GroqClient
from app.llm.types import (
    LLMAuthError,
    LLMBadRequest,
    LLMError,
    LLMRateLimited,
    LLMUnavailable,
)

OK_BODY = {
    "choices": [{"message": {"role": "assistant", "content": "hello", "reasoning": "private"},
                 "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}
TOOL_BODY = {
    "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function",
         "function": {"name": "get_order", "arguments": "{\"order_id\": 1}"}}]},
                 "finish_reason": "tool_calls"}],
    "usage": {"total_tokens": 42},
}


def client(handler, sleeps=None, **kw):
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://groq")
    rec = sleeps if sleeps is not None else []
    return GroqClient(model="test-model", http=http, sleep=rec.append, **kw), rec


def test_plain_reply_is_parsed_and_reasoning_is_ignored():
    c, _ = client(lambda req: httpx.Response(200, json=OK_BODY))
    r = c.chat([{"role": "user", "content": "hi"}])
    assert r.content == "hello" and r.tool_calls == () and r.usage.total_tokens == 15
    assert "private" not in repr(r)


def test_tool_calls_are_parsed():
    c, _ = client(lambda req: httpx.Response(200, json=TOOL_BODY))
    r = c.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
    assert r.content is None
    assert (r.tool_calls[0].id, r.tool_calls[0].name) == ("call_1", "get_order")
    assert json.loads(r.tool_calls[0].arguments) == {"order_id": 1}


def test_request_body_is_deterministic_and_bounded():
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json=OK_BODY)

    c, _ = client(handler)
    c.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function", "function": {}}])
    b = seen["body"]
    assert b["model"] == "test-model" and b["temperature"] == 0
    assert b["max_completion_tokens"] == 3000 and b["tool_choice"] == "auto"


def test_no_tools_means_no_tool_fields():
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json=OK_BODY)

    client(handler)[0].chat([{"role": "user", "content": "hi"}])
    assert "tools" not in seen["body"] and "tool_choice" not in seen["body"]


def test_rate_limit_waits_for_retry_after_then_succeeds():
    replies = [httpx.Response(429, headers={"Retry-After": "3"}, json={"error": {"message": "slow down"}}),
               httpx.Response(200, json=OK_BODY)]
    c, sleeps = client(lambda req: replies.pop(0))
    assert c.chat([{"role": "user", "content": "x"}]).content == "hello"
    assert sleeps == [3.0]


def test_a_huge_retry_after_is_capped():
    replies = [httpx.Response(429, headers={"Retry-After": "9999"}, json={}),
               httpx.Response(200, json=OK_BODY)]
    c, sleeps = client(lambda req: replies.pop(0))
    c.chat([{"role": "user", "content": "x"}])
    assert sleeps == [20.0]


def test_server_errors_are_retried_with_backoff():
    replies = [httpx.Response(503, json={}), httpx.Response(502, json={}), httpx.Response(200, json=OK_BODY)]
    c, sleeps = client(lambda req: replies.pop(0))
    assert c.chat([{"role": "user", "content": "x"}]).content == "hello"
    assert sleeps == [0.5, 1.0]


def test_retries_are_bounded():
    calls = []
    c, _ = client(lambda req: calls.append(1) or httpx.Response(503, json={}), max_retries=2)
    with pytest.raises(LLMUnavailable):
        c.chat([{"role": "user", "content": "x"}])
    assert len(calls) == 3


def test_persistent_rate_limit_raises_rate_limited():
    c, _ = client(lambda req: httpx.Response(429, json={"error": {"message": "no"}}), max_retries=1)
    with pytest.raises(LLMRateLimited):
        c.chat([{"role": "user", "content": "x"}])


def test_timeouts_are_retried_then_reported():
    calls = []

    def handler(req):
        calls.append(1)
        raise httpx.ReadTimeout("slow", request=req)

    c, _ = client(handler, max_retries=1)
    with pytest.raises(LLMUnavailable):
        c.chat([{"role": "user", "content": "x"}])
    assert len(calls) == 2


def test_bad_request_is_not_retried_and_keeps_the_code():
    calls = []
    body = {"error": {"code": "tool_use_failed", "message": "Failed to call a function",
                      "failed_generation": "SECRET CUSTOMER TEXT"}}
    c, _ = client(lambda req: calls.append(1) or httpx.Response(400, json=body))
    with pytest.raises(LLMBadRequest) as exc:
        c.chat([{"role": "user", "content": "x"}])
    assert exc.value.code == "tool_use_failed" and len(calls) == 1
    assert "SECRET CUSTOMER TEXT" not in str(exc.value)


def test_auth_errors_are_not_retried():
    calls = []
    c, _ = client(lambda req: calls.append(1) or httpx.Response(401, json={}))
    with pytest.raises(LLMAuthError):
        c.chat([{"role": "user", "content": "x"}])
    assert len(calls) == 1


def test_weird_success_bodies_become_llm_errors():
    for body in ({}, {"choices": []}, {"choices": [{"nope": 1}]}):
        c, _ = client(lambda req, b=body: httpx.Response(200, json=b))
        with pytest.raises(LLMError):
            c.chat([{"role": "user", "content": "x"}])


def test_missing_key_or_model_fails_fast(monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "groq_api_key", "")
    monkeypatch.setattr(settings, "groq_model", "m")
    with pytest.raises(LLMAuthError, match="GROQ_API_KEY"):
        GroqClient()
    monkeypatch.setattr(settings, "groq_api_key", "k")
    monkeypatch.setattr(settings, "groq_model", "")
    with pytest.raises(LLMError, match="GROQ_MODEL"):
        GroqClient()


GENERATION_ERROR = {"error": {"code": "tool_use_failed", "message": "Failed to call a function",
                              "failed_generation": "<what the model wrote>"}}


def test_failed_generation_is_hidden_by_default():
    c, _ = client(lambda req: httpx.Response(400, json=GENERATION_ERROR))
    with pytest.raises(LLMBadRequest) as exc:
        c.chat([{"role": "user", "content": "x"}])
    assert exc.value.detail is None


def test_debug_mode_exposes_failed_generation_as_a_separate_field_only():
    c, _ = client(lambda req: httpx.Response(400, json=GENERATION_ERROR), debug=True)
    with pytest.raises(LLMBadRequest) as exc:
        c.chat([{"role": "user", "content": "x"}])
    assert exc.value.detail == "<what the model wrote>"
    assert "<what the model wrote>" not in str(exc.value)  # never leaks via the message


def test_the_rejected_generation_is_kept_in_memory_for_recovery_even_without_debug():
    long_generation = "x" * 5000
    body = {"error": {"code": "tool_use_failed", "message": "Failed to call a function",
                      "failed_generation": long_generation}}
    c, _ = client(lambda req: httpx.Response(400, json=body))
    with pytest.raises(LLMBadRequest) as exc:
        c.chat([{"role": "user", "content": "x"}])
    assert exc.value.generated == long_generation  # complete, so it can be parsed
    assert exc.value.detail is None                 # but nothing is exposed for printing
    assert long_generation not in str(exc.value)
