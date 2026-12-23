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
    assert json.loads(tool_msg["content"]) == {
        "success": True, "data": {"echo": "get_order"}, "evidence_ref": "get_order:1"}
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


def test_successful_results_carry_the_reference_the_model_must_cite():
    loop, _, _ = make([use(call("get_order", {"order_id": 7}, "c1")), say("x")])
    loop.run()
    tool_msg = next(m for m in loop.messages if m["role"] == "tool")
    assert json.loads(tool_msg["content"])["evidence_ref"] == "get_order:7"
    assert "get_order:7" in loop.evidence  # and it is the same key the grounding check uses


def test_failed_results_carry_no_reference():
    loop, _, _ = make([use(call("get_order", {"order_id": 7}, "c1")), say("x")],
                      execute=FakeExec(lambda n, r: fail("ORDER_NOT_FOUND", "no")))
    loop.run()
    tool_msg = next(m for m in loop.messages if m["role"] == "tool")
    assert "evidence_ref" not in json.loads(tool_msg["content"])


def test_errors_that_are_not_consecutive_do_not_accumulate():
    script = [LLMBadRequest("bad", "tool_use_failed"), use(call("get_order", {"order_id": 1}, "c1")),
              LLMBadRequest("bad", "tool_use_failed"), say("finished")]
    loop, _, _ = make(script, max_model_errors=1)
    stop = loop.run()
    assert stop.reason == "final_answer" and stop.final_text == "finished"


def test_model_error_events_explain_what_the_provider_said():
    loop, _, _ = make([LLMBadRequest("Failed to call a function", "tool_use_failed", detail="<garbled>"),
                       say("ok")])
    loop.run()
    event = next(e for e in loop.events if e["type"] == "model_error")
    assert event["code"] == "tool_use_failed" and "Failed to call" in event["message"]
    assert event["detail"] == "<garbled>"


# ---------------------------------------------------------------- finishing via the final tool
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

from app.agents.loop import FinalTool, schema_for  # noqa: E402


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: str = Field(min_length=1)
    refs: list[str] = Field(min_length=1)


def _check(answer, evidence):
    return [f"unknown ref {r}" for r in answer.refs if r not in evidence]


FINAL = FinalTool(name="submit_answer", description="Submit the answer.",
                  args_model=Answer, validate=_check)


def make_final(script, **kw):
    llm = ScriptedLLM(script)
    ctx = SimpleNamespace(session=MagicMock(), customer_id=1)
    loop = ToolLoop(llm, system_prompt="SYS", allowed=ALLOWED, ctx=ctx, execute=FakeExec(),
                    final_tool=FINAL, **kw)
    loop.add_user("hello")
    return loop, llm


def submit(refs=("get_order:1",), verdict="ok", call_id="s"):
    return call("submit_answer", {"verdict": verdict, "refs": list(refs)}, call_id)


def test_the_final_tool_is_offered_next_to_the_read_tools():
    loop, llm = make_final([say("x")])
    loop.run()
    shown = {s["function"]["name"] for s in llm.calls[0]["tools"]}
    assert shown == set(ALLOWED) | {"submit_answer"}


def test_submitting_ends_the_loop_with_the_validated_answer():
    loop, _ = make_final([use(call("get_order", {"order_id": 1}, "a")), use(submit())])
    stop = loop.run()
    assert stop.reason == "submitted" and stop.final_value.verdict == "ok"
    last = json.loads(loop.messages[-1]["content"])
    assert last == {"success": True, "data": {"accepted": True}}


def test_a_submission_can_cite_evidence_gathered_in_the_same_step():
    loop, _ = make_final([use(call("get_order", {"order_id": 1}, "a"), submit())])
    assert loop.run().reason == "submitted"


def test_a_bad_submission_is_bounced_and_the_model_can_fix_it():
    script = [use(submit(("get_order:9",), call_id="s1")),
              use(call("get_order", {"order_id": 9}, "a")),
              use(submit(("get_order:9",), call_id="s2"))]
    loop, _ = make_final(script)
    stop = loop.run()
    assert stop.reason == "submitted"
    bounced = json.loads(next(m for m in loop.messages if m.get("tool_call_id") == "s1")["content"])
    assert bounced["error_code"] == "SUBMISSION_REJECTED" and "unknown ref get_order:9" in bounced["message"]
    assert [e["accepted"] for e in loop.events if e["type"] == "submit"] == [False, True]


def test_schema_errors_are_reported_without_echoing_values():
    bad = call("submit_answer", {"verdict": "", "refs": ["SECRET"], "extra": 1}, "s")
    loop, _ = make_final([use(bad), say("done")])
    loop.run()
    bounced = json.loads(next(m for m in loop.messages if m.get("tool_call_id") == "s")["content"])
    assert "extra" in bounced["message"] and "SECRET" not in bounced["message"]


def test_too_many_rejections_end_in_invalid_output():
    loop, _ = make_final([use(submit(("nope:1",), call_id=f"s{i}")) for i in range(5)], max_rejections=2)
    stop = loop.run()
    assert stop.reason == "invalid_output" and stop.problems and loop.steps == 3


def test_a_second_submission_in_the_same_step_is_refused():
    both = use(call("get_order", {"order_id": 1}, "a"), submit(call_id="s1"), submit(call_id="s2"))
    loop, _ = make_final([both])
    assert loop.run().reason == "submitted"
    second = json.loads(next(m for m in loop.messages if m.get("tool_call_id") == "s2")["content"])
    assert second["error_code"] == "DUPLICATE_SUBMISSION"


def test_plain_text_answers_still_work_as_a_fallback():
    loop, _ = make_final([say("plain text answer")])
    stop = loop.run()
    assert stop.reason == "final_answer" and stop.final_text == "plain text answer"


def test_the_final_tool_schema_is_flat_for_any_provider():
    text = json.dumps(schema_for(Answer))
    assert "$ref" not in text and "$defs" not in text and "title" not in text


def test_a_custom_retry_message_is_used_when_configured():
    loop, llm, _ = make([LLMBadRequest("bad", "tool_use_failed"), say("ok")], nudge="CUSTOM RETRY TEXT")
    loop.run()
    assert llm.calls[1]["messages"][-1]["content"] == "CUSTOM RETRY TEXT"


def test_nudge_surfaces_provider_error_and_final_retry_drops_tools_when_evidence_exists():
    script = [
        use(call("get_order", {"order_id": 1}, "a")),
        LLMBadRequest("attempted to call tool 'submit_typo'", "tool_use_failed"),
        LLMBadRequest("attempted to call tool 'submit_typo2'", "tool_use_failed"),
        say("plain json fallback"),
    ]
    loop, llm, _ = make(script, max_model_errors=2)
    stop = loop.run()
    assert stop.reason == "final_answer" and stop.final_text == "plain json fallback"
    assert "attempted to call tool 'submit_typo'" in llm.calls[2]["messages"][-1]["content"]
    assert llm.calls[2]["tools"] is not None
    assert llm.calls[3]["tools"] is None


# ---------------------------------------------------------------- recovering a mislabelled final call
