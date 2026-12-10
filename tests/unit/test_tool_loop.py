import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from app.agents.loop import MAX_CALLS_PER_STEP, ToolLoop
from app.llm.types import LLMBadRequest, LLMUnavailable
from app.tools.base import fail, ok
from tests.fakes import ScriptedLLM, call, say, use

ALLOWED = frozenset({"get_order", "get_return_status"})


class FakeExec:
    def __init__(self, result=None):
        self.calls = []
        self.result = result or (lambda name, raw: ok({"echo": name}))

    def __call__(self, name, raw_args, ctx, *, allowed):
        self.calls.append((name, raw_args, frozenset(allowed)))
        return self.result(name, raw_args)


def make(script, execute=None, **kw):
    llm = ScriptedLLM(script)
    ex = execute or FakeExec()
    ctx = SimpleNamespace(session=MagicMock(), customer_id=1)
    loop = ToolLoop(llm, system_prompt="SYS", allowed=ALLOWED, ctx=ctx, execute=ex, **kw)
    loop.add_user("hello")
    return loop, llm, ex


def test_a_direct_answer_needs_one_step():
    loop, llm, _ = make([say("done")])
    stop = loop.run()
    assert (stop.reason, stop.final_text, loop.steps) == ("final_answer", "done", 1)


def test_tool_call_then_answer_builds_a_valid_history():
    loop, llm, ex = make([use(call("get_order", {"order_id": 1}, "c1")), say("final")])
    stop = loop.run()
    assert stop.reason == "final_answer" and loop.steps == 2
    roles = [m["role"] for m in loop.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assistant, tool_msg = loop.messages[2], loop.messages[3]
    assert assistant["tool_calls"][0]["id"] == "c1"
    assert tool_msg["tool_call_id"] == "c1"
    assert json.loads(tool_msg["content"]) == {"success": True, "data": {"echo": "get_order"}}
    assert ex.calls[0][2] == ALLOWED  # dispatcher got the agent's allowed set


def test_the_model_is_only_shown_its_allowed_tools():
    loop, llm, _ = make([say("x")])
    loop.run()
    shown = {s["function"]["name"] for s in llm.calls[0]["tools"]}
    assert shown == set(ALLOWED)


def test_every_parallel_call_gets_an_answer():
    two = use(call("get_order", {"order_id": 1}, "a"), call("get_return_status", {"order_id": 1}, "b"))
    loop, _, ex = make([two, say("ok")])
    loop.run()
    answered = [m["tool_call_id"] for m in loop.messages if m["role"] == "tool"]
    assert answered == ["a", "b"] and len(ex.calls) == 2


def test_calls_beyond_the_per_step_limit_are_answered_but_not_run():
    many = use(*[call("get_order", {"order_id": i + 1}, f"c{i}") for i in range(MAX_CALLS_PER_STEP + 2)])
    loop, _, ex = make([many, say("ok")])
    loop.run()
    tool_msgs = [m for m in loop.messages if m["role"] == "tool"]
    assert len(tool_msgs) == MAX_CALLS_PER_STEP + 2
    assert len(ex.calls) == MAX_CALLS_PER_STEP
    assert json.loads(tool_msgs[-1]["content"])["error_code"] == "TOO_MANY_TOOL_CALLS"


def test_the_step_limit_stops_a_looping_model():
    loop, llm, _ = make([use(call("get_order", {"order_id": 1}, f"c{i}")) for i in range(10)], max_steps=3)
    assert loop.run().reason == "max_steps"
    assert loop.steps == 3 and len(llm.calls) == 3


def test_the_token_budget_stops_the_loop():
    loop, _, _ = make([use(call("get_order", {"order_id": 1}, "c1"), tokens=900), say("x")],
                      max_total_tokens=500)
    assert loop.run().reason == "token_budget"


def test_provider_outage_ends_the_loop_without_raising():
    loop, _, _ = make([LLMUnavailable("down")])
    assert loop.run().reason == "model_error"
    assert loop.events[-1]["type"] == "model_error"


def test_a_malformed_tool_call_gets_one_nudge_then_recovers():
    loop, llm, _ = make([LLMBadRequest("bad", "tool_use_failed"), say("recovered")])
    stop = loop.run()
    assert stop.reason == "final_answer" and stop.final_text == "recovered"
    assert "malformed" in llm.calls[1]["messages"][-1]["content"]


def test_repeated_malformed_calls_give_up():
    loop, _, _ = make([LLMBadRequest("bad", "tool_use_failed")] * 5, max_model_errors=2)
    assert loop.run().reason == "model_error"
    assert loop.model_errors == 3


def test_other_bad_requests_are_not_nudged():
    loop, llm, _ = make([LLMBadRequest("nope", "invalid_request_error")])
    assert loop.run().reason == "model_error" and len(llm.calls) == 1


def test_only_role_content_and_tool_calls_are_kept_in_history():
    loop, _, _ = make([use(call("get_order", {"order_id": 1}, "c1")), say("x")])
    loop.run()
    for m in loop.messages:
        assert set(m) <= {"role", "content", "tool_calls", "tool_call_id"}


def test_evidence_records_only_successful_calls():
    def result(name, raw):
        order_id = json.loads(raw)["order_id"]
        return ok({"id": order_id}) if order_id == 1 else fail("ORDER_NOT_FOUND", "no")

    two = use(call("get_order", {"order_id": 1}, "a"), call("get_order", {"order_id": 2}, "b"))
    loop, _, _ = make([two, say("x")], execute=FakeExec(result))
    loop.run()
    assert loop.evidence == {"get_order:1": {"id": 1}}


def test_events_describe_what_happened_without_message_content():
    loop, _, _ = make([use(call("get_order", {"order_id": 1}, "c1")), say("secret final text")])
    loop.run()
    kinds = [e["type"] for e in loop.events]
    assert kinds == ["model", "tool", "model"]
    assert "secret final text" not in json.dumps(loop.events)
