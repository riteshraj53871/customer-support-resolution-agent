
"""Dispatcher and schema tests. No database needed: validation fails before any query."""
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.policies.loader import load_policy_directory
from app.tools import registry
from app.tools.read_tools import PolicyKey
from app.tools.registry import (
    INVESTIGATION_TOOLS,
    POLICY_TOOLS,
    RESOLUTION_TOOLS,
    TOOLS,
    execute_tool,
    tool_specs,
)

ALL = frozenset(TOOLS)


@pytest.fixture
def ctx():
    return SimpleNamespace(session=MagicMock(), customer_id=1)


def run(name, args, ctx, allowed=ALL):
    return execute_tool(name, args, ctx, allowed=allowed)


def test_unknown_tool(ctx):
    r = run("delete_everything", {}, ctx)
    assert r == {"success": False, "error_code": "UNKNOWN_TOOL", "retryable": False,
                 "message": "Tool 'delete_everything' is not available."}


def test_tool_outside_the_agents_set_looks_like_an_unknown_tool(ctx):
    r = run("get_order", {"order_id": 1}, ctx, allowed=POLICY_TOOLS)
    assert r["error_code"] == "UNKNOWN_TOOL"
    ctx.session.scalar.assert_not_called()


@pytest.mark.parametrize("raw", ["{not json", "[1, 2]", '"text"', "42"])
def test_bad_json_or_non_object(ctx, raw):
    r = run("get_order", raw, ctx)
    assert r["error_code"] == "INVALID_ARGUMENTS" and r["retryable"] is True


def test_model_cannot_supply_a_customer_id(ctx):
    r = run("get_order", {"order_id": 5, "customer_id": 999}, ctx)
    assert r["success"] is False and r["error_code"] == "INVALID_ARGUMENTS"
    assert "customer_id" in r["message"]
    ctx.session.scalar.assert_not_called()  # nothing was queried


@pytest.mark.parametrize("args", [{}, {"order_id": 0}, {"order_id": -3}, {"order_id": "abc"},
                                  {"order_id": 1.5}])
def test_invalid_order_ids(ctx, args):
    assert run("get_order", args, ctx)["error_code"] == "INVALID_ARGUMENTS"


def test_error_message_does_not_echo_the_values_sent(ctx):
    r = run("get_order", {"order_id": "SECRET-VALUE-123"}, ctx)
    assert "SECRET-VALUE-123" not in json.dumps(r)


def test_missing_arguments_are_rejected(ctx):
    assert run("get_order", "", ctx)["error_code"] == "INVALID_ARGUMENTS"


def test_policy_query_validation(ctx):
    assert run("search_policy", {"query": "x"}, ctx)["error_code"] == "INVALID_ARGUMENTS"
    bad_key = {"query": "return window", "doc_keys": ["../../etc/passwd"]}
    assert run("search_policy", bad_key, ctx)["error_code"] == "INVALID_ARGUMENTS"
    assert run("search_policy", {"query": "return window", "as_of": "2020-01-01"}, ctx)[
        "error_code"
    ] == "INVALID_ARGUMENTS"  # the model cannot choose the policy date


def test_a_crashing_tool_returns_a_generic_error_and_rolls_back(ctx, monkeypatch):
    def boom(c, a):
        raise RuntimeError("password=hunter2 at /srv/app/secret.py")

    monkeypatch.setitem(registry.TOOLS, "get_order",
                        dataclasses.replace(TOOLS["get_order"], handler=boom))
    r = run("get_order", {"order_id": 1}, ctx)
    assert r["error_code"] == "INTERNAL_ERROR" and r["retryable"] is False
    assert "hunter2" not in json.dumps(r)
    ctx.session.rollback.assert_called_once()


# ---------------------------------------------------------------- schemas and tool sets
def test_specs_are_well_formed():
    specs = tool_specs(ALL)
    assert {s["function"]["name"] for s in specs} == set(TOOLS)
    for s in specs:
        params = s["function"]["parameters"]
        assert s["type"] == "function" and s["function"]["description"]
        assert params["type"] == "object"
        assert params["additionalProperties"] is False
        assert "title" not in json.dumps(params)


def test_no_tool_exposes_identity_or_privileged_parameters():
    forbidden = ("customer", "reviewer", "approval", "credential", "as_of", "idempotency")
    text = json.dumps(tool_specs(ALL)).lower()
    for word in forbidden:
        assert word not in text, f"'{word}' must not appear in any model-facing schema"


def test_specialists_get_least_privilege():
    assert INVESTIGATION_TOOLS.isdisjoint(POLICY_TOOLS)
    assert not RESOLUTION_TOOLS
    assert INVESTIGATION_TOOLS | POLICY_TOOLS == set(TOOLS)
    for name in TOOLS:  # nothing that writes or moves money exists yet
        assert not name.startswith(("execute", "create", "update", "issue", "send"))


def test_policy_key_enum_matches_the_real_policy_files():
    keys = {p.doc_key for p in load_policy_directory(Path("data/policies"))}
    assert keys == set(PolicyKey.__args__)