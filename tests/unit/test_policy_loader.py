from datetime import date
from pathlib import Path

import pytest

from app.policies.loader import (
    PolicyFormatError,
    load_policy_directory,
    parse_policy_text,
    validate_versions,
)

GOOD = """---
doc_key: sample_policy
version: 1
title: Sample Policy
effective_from: 2026-01-01
effective_to:
---

## Section 1: First
Alpha text.

## Section 2: Second
Beta text
on two lines.
"""


def parse(text=GOOD, source="sample.md"):
    return parse_policy_text(text, source)


def test_parses_header_and_sections():
    p = parse()
    assert (p.doc_key, p.version, p.title) == ("sample_policy", 1, "Sample Policy")
    assert p.effective_from == date(2026, 1, 1)
    assert p.effective_to is None
    assert [s.number for s in p.sections] == [1, 2]
    assert p.sections[1].content == "Beta text\non two lines."


def test_citation_format():
    assert parse().citation(2) == "sample_policy_v1:section_2"


def test_windows_line_endings_give_the_same_hash():
    assert parse(GOOD).content_hash == parse(GOOD.replace("\n", "\r\n")).content_hash


@pytest.mark.parametrize(
    "broken, message",
    [
        (GOOD.replace("doc_key: sample_policy\n", ""), "doc_key"),
        (GOOD.replace("2026-01-01", "01/01/2026"), "YYYY-MM-DD"),
        (GOOD.replace("version: 1", "version: one"), "integer"),
        (GOOD.replace("effective_to:", "effective_to: 2025-01-01"), "before"),
        (GOOD.replace("## Section 2", "## Section 3"), "numbered"),
        (GOOD.replace("Alpha text.", ""), "empty"),
        ("## Section 1: No header\ntext", "header"),
        (GOOD.replace("---\n\n## Section 1", "---\nstray text\n## Section 1"), "before the first section"),
    ],
)
def test_bad_files_are_rejected(broken, message):
    with pytest.raises(PolicyFormatError, match=message):
        parse(broken)


def make(version, start, end):
    text = GOOD.replace("version: 1", f"version: {version}").replace(
        "effective_from: 2026-01-01", f"effective_from: {start}"
    ).replace("effective_to:", f"effective_to: {end}" if end else "effective_to:")
    return parse(text, f"v{version}.md")


def test_non_overlapping_versions_are_accepted():
    validate_versions([make(1, "2025-01-01", "2026-06-30"), make(2, "2026-07-01", "")])


def test_overlapping_versions_are_rejected():
    with pytest.raises(PolicyFormatError, match="overlap"):
        validate_versions([make(1, "2025-01-01", "2026-07-15"), make(2, "2026-07-01", "")])


def test_an_open_ended_old_version_is_rejected():
    with pytest.raises(PolicyFormatError, match="overlap"):
        validate_versions([make(1, "2025-01-01", ""), make(2, "2026-07-01", "")])


def test_real_policy_files_are_valid():
    """Guards the files in data/policies against typos."""
    policies = load_policy_directory(Path("data/policies"))
    citations = [p.citation(s.number) for p in policies for s in p.sections]
    assert len(citations) == len(set(citations))
    keys = {p.doc_key for p in policies}
    assert {"refund_policy", "return_policy", "damaged_items_policy",
            "shipping_delays_policy", "exceptions_policy"} <= keys
