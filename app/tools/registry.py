
"""Tool registry, per-agent tool sets, and the dispatcher the workflow calls."""
import json
import logging
from datetime import date
from typing import Any

from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.policies.embeddings import get_embedder
from app.services.shipping_client import ShippingClient
from app.tools.base import Tool, ToolContext, ToolError, fail, ok
from app.tools.read_tools import READ_TOOLS

log = logging.getLogger(__name__)

TOOLS: dict[str, Tool] = {t.name: t for t in READ_TOOLS}

# Least privilege: each specialist only gets the tools it needs.
# No tool that moves money exists yet; write tools arrive in Week 3 behind approval.
INVESTIGATION_TOOLS = frozenset(
    {
        "get_order",
        "get_return_status",
        "get_payment_status",
        "get_refund_eligibility",
        "get_shipment_status",
        "get_refund_status",
        "get_ticket",
    }
)
POLICY_TOOLS = frozenset({"search_policy"})
RESOLUTION_TOOLS: frozenset[str] = frozenset()  # proposes from evidence; never acts


def _strip_titles(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _strip_titles(v) for k, v in node.items() if k != "title"}
    if isinstance(node, list):
        return [_strip_titles(v) for v in node]
    return node


def tool_specs(names: frozenset[str] | set[str]) -> list[dict]:
    """OpenAI-style function specs (what Groq expects), for just the allowed tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": _strip_titles(t.args_model.model_json_schema()),
            },
        }
        for t in (TOOLS[n] for n in sorted(names))
    ]


def _describe(exc: ValidationError) -> str:
    # Field names and messages only. Never echo the values the model sent.
    parts = []
    for err in exc.errors():
        where = ".".join(str(p) for p in err["loc"]) or "arguments"
        parts.append(f"{where}: {err['msg']}")
    return "Invalid arguments. " + "; ".join(parts)


def execute_tool(
    name: str,
    raw_arguments: str | dict | None,
    ctx: ToolContext,
    *,
    allowed: frozenset[str] | set[str],
) -> dict:
    """Run one model-requested tool call. Always returns a structured dict, never raises."""
    # A tool that doesn't exist and one this agent isn't allowed to use look identical.
    if name not in allowed or name not in TOOLS:
        return fail("UNKNOWN_TOOL", f"Tool '{name}' is not available.")
    tool = TOOLS[name]

    try:
        if raw_arguments is None or raw_arguments == "":
            payload: Any = {}
        elif isinstance(raw_arguments, str):
            payload = json.loads(raw_arguments)
        else:
            payload = raw_arguments
    except json.JSONDecodeError:
        return fail("INVALID_ARGUMENTS", "Arguments must be valid JSON.", retryable=True)
    if not isinstance(payload, dict):
        return fail("INVALID_ARGUMENTS", "Arguments must be a JSON object.", retryable=True)

    try:
        args = tool.args_model.model_validate(payload)
    except ValidationError as exc:
        return fail("INVALID_ARGUMENTS", _describe(exc), retryable=True)

    try:
        return ok(tool.handler(ctx, args))
    except ToolError as exc:
        return fail(exc.error_code, exc.message, exc.retryable)
    except Exception:  # noqa: BLE001 - the model must never see a stack trace
        log.exception("tool %s crashed", name)
        ctx.session.rollback()
        return fail("INTERNAL_ERROR", "The tool failed unexpectedly.", retryable=False)


def make_context(session: Session, customer_id: int, as_of: date | None = None) -> ToolContext:
    """Build the privileged context from the AUTHENTICATED request."""
    return ToolContext(
        session=session,
        customer_id=customer_id,
        shipping=ShippingClient(),
        embedder=get_embedder(),
        as_of=as_of or date.today(),
    )
