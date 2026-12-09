"""Needs Postgres with migrations applied (docker compose up -d; alembic upgrade head).
Skipped automatically otherwise. Everything runs in a transaction that is rolled back."""
from datetime import date

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.db.session import engine
from app.policies.ingest import PolicyChangedError, ingest_policies
from app.policies.loader import parse_policy_text
from app.policies.retrieval import active_versions, search_policy
from tests.fakes import HashingEmbedder

DOC = """---
doc_key: t_refund
version: {version}
title: Test Refund Policy
effective_from: {start}
effective_to: {end}
---

## Section 1: Return window
The return must be received within {days} days of delivery.

## Section 2: Approval
A support reviewer must approve every refund.

## Section 3: Shipping delays
A delayed parcel is escalated after five business days.
"""


def policy(version, start, end, days):
    return parse_policy_text(
        DOC.format(version=version, start=start, end=end, days=days), f"t_refund_v{version}.md"
    )


V1 = policy(1, "2025-01-01", "2026-06-30", 14)
V2 = policy(2, "2026-07-01", "", 30)
EMB = HashingEmbedder()


@pytest.fixture
def session():
    try:
        with engine.connect() as conn:
            has_tables = inspect(conn).has_table("policy_chunks")
    except OperationalError:
        pytest.skip("Postgres is not running")
    if not has_tables:
        pytest.skip("run 'alembic upgrade head' first")
    with Session(engine) as s:
        yield s
        s.rollback()  # nothing from these tests is ever committed


def test_ingest_is_idempotent(session):
    first = ingest_policies(session, [V1, V2], EMB)
    assert first.added == ["t_refund v1", "t_refund v2"]
    again = ingest_policies(session, [V1, V2], EMB)
    assert again.unchanged == ["t_refund v1", "t_refund v2"] and not again.added


def test_editing_a_published_version_is_refused(session):
    ingest_policies(session, [V2], EMB)
    edited = policy(2, "2026-07-01", "", 45)  # same version, different text
    with pytest.raises(PolicyChangedError, match="version 3"):
        ingest_policies(session, [edited], EMB)


def test_force_replaces_an_edited_version(session):
    ingest_policies(session, [V2], EMB)
    edited = policy(2, "2026-07-01", "", 45)
    assert ingest_policies(session, [edited], EMB, force=True).replaced == ["t_refund v2"]
    hits = search_policy(session, "return window days", EMB, doc_keys=["t_refund"],
                         as_of=date(2026, 12, 8), top_k=1)
    assert "45 days" in hits[0].content


def test_a_new_embedding_model_triggers_reembedding(session):
    ingest_policies(session, [V2], EMB)
    other = HashingEmbedder(model_name="another-model")
    assert ingest_policies(session, [V2], other).reembedded == ["t_refund v2"]


def test_wrong_dimension_is_refused(session):
    with pytest.raises(ValueError, match="dimension"):
        ingest_policies(session, [V2], HashingEmbedder(dim=128))


def test_search_returns_the_matching_section_with_a_citation(session):
    ingest_policies(session, [V2], EMB)
    hits = search_policy(session, "who must approve a refund", EMB,
                         doc_keys=["t_refund"], as_of=date(2026, 12, 8), top_k=1)
    assert hits[0].citation == "t_refund_v2:section_2"
    assert hits[0].version == 2


def test_search_uses_the_version_in_force_on_the_date(session):
    ingest_policies(session, [V1, V2], EMB)
    ask = lambda day: search_policy(  # noqa: E731
        session, "days to receive the return after delivery", EMB,
        doc_keys=["t_refund"], as_of=day, top_k=1)[0]
    assert ask(date(2026, 3, 1)).version == 1 and "14 days" in ask(date(2026, 3, 1)).content
    assert ask(date(2026, 12, 8)).version == 2 and "30 days" in ask(date(2026, 12, 8)).content
    assert ask(date(2026, 6, 30)).version == 1  # last day of v1
    assert ask(date(2026, 7, 1)).version == 2   # first day of v2


def test_no_applicable_policy_returns_an_empty_list(session):
    ingest_policies(session, [V1, V2], EMB)
    before_any = search_policy(session, "return window", EMB, doc_keys=["t_refund"],
                               as_of=date(2024, 1, 1))
    assert before_any == []  # the caller must escalate, not guess
    assert search_policy(session, "return window", EMB, doc_keys=["does_not_exist"]) == []


def test_vectors_from_another_model_are_never_compared(session):
    ingest_policies(session, [V2], EMB)
    other = HashingEmbedder(model_name="another-model")
    assert search_policy(session, "return window", other, doc_keys=["t_refund"],
                         as_of=date(2026, 12, 8)) == []


def test_active_versions(session):
    ingest_policies(session, [V1, V2], EMB)
    assert active_versions(session, date(2026, 3, 1))["t_refund"] == 1
    assert active_versions(session, date(2026, 12, 8))["t_refund"] == 2
