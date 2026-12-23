import json

import pytest
from pydantic import BaseModel, ConfigDict, Field

from app.llm.recovery import MislabelRecovery, arguments_from_generation
from app.llm.types import LLMBadRequest, LLMUnavailable
from tests.fakes import ScriptedLLM, call, say, use

FINAL = "submit_answer"
VALID = {"verdict": "ok", "refs": ["get_order:1"]}
TOOLS = [{"type": "function", "function": {"name": "get_order"}},
         {"type": "function", "function": {"name": FINAL}}]


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: str = Field(min_length=1)
    refs: list[str] = Field(min_length=1)


def generation(name, args, wrap=False, string_args=False):
    body = {"name": name, "arguments": json.dumps(args) if string_args else args}
    text = json.dumps(body)
    return f"<tool_call>\n{text}\n</tool_call>" if wrap else text


def rejected(generated, code="tool_use_failed"):
    return LLMBadRequest(
        "attempted to call tool 'json' which was not in request.tools", code, generated=generated)


def wrapped(script, **kw):
    return MislabelRecovery(ScriptedLLM(script), final_tool_name=FINAL, args_model=Answer, **kw)


def test_a_wrongly_named_final_call_becomes_a_normal_call_to_the_final_tool():
    w = wrapped([rejected(generation("json", VALID))])
    reply = w.chat([], TOOLS)
    assert reply.content is None and len(reply.tool_calls) == 1
    assert reply.tool_calls[0].name == FINAL
    assert json.loads(reply.tool_calls[0].arguments) == VALID
    assert w.recovered == 1


def test_typos_wrapper_tags_and_string_arguments_do_not_matter():
    gen = generation("submit_evention_summary", VALID, wrap=True, string_args=True)
    reply = wrapped([rejected(gen)]).chat([], TOOLS)
    assert reply.tool_calls[0].name == FINAL


def test_normal_replies_pass_through_untouched():
    reply = say("hello")
    w = wrapped([reply])
    assert w.chat([], TOOLS) is reply and w.recovered == 0


def test_other_errors_pass_through_untouched():
    with pytest.raises(LLMUnavailable):
        wrapped([LLMUnavailable("down")]).chat([], TOOLS)


@pytest.mark.parametrize("args", [
    {"verdict": "", "refs": ["x"]},                    # fails the schema
    {"verdict": "ok", "refs": ["x"], "extra": 1},      # unknown field (strict schema)
    {"order_id": 5},                                   # a garbled read-tool call, not an answer
])
def test_arguments_that_are_not_a_valid_answer_are_not_recovered(args):
    err = rejected(generation("get_ordr", args))
    with pytest.raises(LLMBadRequest) as caught:
        wrapped([err]).chat([], TOOLS)
    assert caught.value is err  # the ORIGINAL error, so the caller's normal retry path runs


@pytest.mark.parametrize("generated", [None, "", "I will now call the tool {oops", "no braces at all"])
def test_unusable_text_is_not_recovered(generated):
    with pytest.raises(LLMBadRequest):
        wrapped([rejected(generated)]).chat([], TOOLS)


def test_only_tool_use_failed_errors_are_recovered():
    with pytest.raises(LLMBadRequest):
        wrapped([rejected(generation("json", VALID), code="invalid_request_error")]).chat([], TOOLS)


def test_nothing_is_recovered_when_the_final_tool_was_not_offered():
    only_read_tools = [TOOLS[0]]
    with pytest.raises(LLMBadRequest):
        wrapped([rejected(generation("json", VALID))]).chat([], only_read_tools)
    with pytest.raises(LLMBadRequest):
        wrapped([rejected(generation("json", VALID))]).chat([], None)


def test_each_recovered_call_gets_its_own_id():
    w = wrapped([rejected(generation("json", VALID)), rejected(generation("commentary", VALID))])
    ids = [w.chat([], TOOLS).tool_calls[0].id, w.chat([], TOOLS).tool_calls[0].id]
    assert ids == ["recovered_1", "recovered_2"] and w.recovered == 2


def test_the_callback_fires_and_other_attributes_come_from_the_wrapped_client():
    seen = []
    w = wrapped([rejected(generation("json", VALID))], on_recovered=lambda: seen.append(1))
    w.chat([], TOOLS)
    assert seen == [1]
    assert w.calls and w.calls[0]["tools"] == TOOLS  # .calls lives on the inner ScriptedLLM


def test_the_rejected_text_is_not_kept_anywhere_on_the_wrapper():
    secret = "PRIVATE-CUSTOMER-TEXT-123"
    w = wrapped([rejected(generation("json", {"verdict": secret, "refs": ["a"]}))])
    reply = w.chat([], TOOLS)
    assert secret in reply.tool_calls[0].arguments          # it is the answer itself
    assert secret not in repr(w.__dict__.keys())            # but nothing else stores it
    assert not any(isinstance(v, str) and secret in v for v in w.__dict__.values())


@pytest.mark.parametrize("text, expected", [
    ('{"name": "json", "arguments": {"a": 1}}', {"a": 1}),
    ('{"name": "json", "arguments": "{\\"a\\": 1}"}', {"a": 1}),
    ('<tool_call>{"name": "x", "arguments": {"a": 1}}</tool_call>', {"a": 1}),
    ('{"a": 1}', {"a": 1}),
    ('{"name": "json", "arguments": "not json"}', None),
    ('{"name": "json", "arguments": [1, 2]}', None),
    ("[1, 2]", None),
])
def test_arguments_from_generation(text, expected):
    assert arguments_from_generation(text) == expected


def test_the_investigation_client_recovers_a_real_evidence_summary():
    from app.agents.investigation import SUBMIT_TOOL
    from app.agents.wiring import investigation_llm

    summary = {"order_id": 5, "complaint_summary": "Refund question.",
               "facts": [{"statement": "Order delivered.", "evidence_refs": ["get_order:5"]}],
               "missing_information": [], "suspicious_instructions_seen": False}
    tools = [{"type": "function", "function": {"name": SUBMIT_TOOL}}]

    reply = investigation_llm(ScriptedLLM([rejected(generation("commentary", summary))])).chat([], tools)
    assert reply.tool_calls[0].name == SUBMIT_TOOL
    assert json.loads(reply.tool_calls[0].arguments)["order_id"] == 5

    not_an_answer = {**summary, "refund_approved": True}  # the real schema forbids extra fields
    with pytest.raises(LLMBadRequest):
        investigation_llm(ScriptedLLM([rejected(generation("commentary", not_an_answer))])).chat([], tools)
