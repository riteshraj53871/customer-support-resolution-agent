
"""Parse policy files (Markdown with a small header) into validated objects.

File format:

    ---
    doc_key: refund_policy
    version: 2
    title: Refund Policy
    effective_from: 2026-07-01
    effective_to:                (empty = still in force)
    ---

    ## Section 1: Scope
    Text...
"""
import hashlib
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

REQUIRED_FIELDS = ("doc_key", "version", "title", "effective_from")
SECTION_RE = re.compile(r"^## Section (\d+): (.+)$")


class PolicyFormatError(ValueError):
    pass


@dataclass(frozen=True)
class PolicySection:
    number: int
    title: str
    content: str


@dataclass(frozen=True)
class ParsedPolicy:
    doc_key: str
    version: int
    title: str
    effective_from: date
    effective_to: date | None
    source_uri: str
    content_hash: str
    sections: tuple[PolicySection, ...]

    def citation(self, section_number: int) -> str:
        return f"{self.doc_key}_v{self.version}:section_{section_number}"


def _parse_date(value: str, field: str, source: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise PolicyFormatError(f"{source}: {field} must be YYYY-MM-DD, got {value!r}") from None


def parse_policy_text(text: str, source_uri: str) -> ParsedPolicy:
    # Normalize line endings so the hash is identical on Windows and Linux checkouts.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    lines = text.strip("\n").split("\n")
    if not lines or lines[0].strip() != "---":
        raise PolicyFormatError(f"{source_uri}: file must start with a '---' header block")
    try:
        end = lines.index("---", 1)
    except ValueError:
        raise PolicyFormatError(f"{source_uri}: header block is not closed with '---'") from None

    header: dict[str, str] = {}
    for line in lines[1:end]:
        if not line.strip():
            continue
        if ":" not in line:
            raise PolicyFormatError(f"{source_uri}: bad header line {line!r}")
        key, _, value = line.partition(":")
        header[key.strip()] = value.strip()

    for field in REQUIRED_FIELDS:
        if not header.get(field):
            raise PolicyFormatError(f"{source_uri}: missing header field '{field}'")

    try:
        version = int(header["version"])
    except ValueError:
        raise PolicyFormatError(f"{source_uri}: version must be an integer") from None
    if version < 1:
        raise PolicyFormatError(f"{source_uri}: version must be 1 or higher")

    effective_from = _parse_date(header["effective_from"], "effective_from", source_uri)
    effective_to = (
        _parse_date(header["effective_to"], "effective_to", source_uri)
        if header.get("effective_to")
        else None
    )
    if effective_to is not None and effective_to < effective_from:
        raise PolicyFormatError(f"{source_uri}: effective_to is before effective_from")

    # Sections
    sections: list[PolicySection] = []
    current: tuple[int, str] | None = None
    buffer: list[str] = []

    def flush() -> None:
        if current is None:
            return
        body = "\n".join(buffer).strip()
        if not body:
            raise PolicyFormatError(f"{source_uri}: section {current[0]} is empty")
        sections.append(PolicySection(current[0], current[1], body))

    for line in lines[end + 1 :]:
        match = SECTION_RE.match(line.strip())
        if match:
            flush()
            current = (int(match.group(1)), match.group(2).strip())
            buffer = []
        elif current is not None:
            buffer.append(line)
        elif line.strip():
            raise PolicyFormatError(f"{source_uri}: text found before the first section heading")
    flush()

    if not sections:
        raise PolicyFormatError(f"{source_uri}: no '## Section N: Title' headings found")
    numbers = [s.number for s in sections]
    if numbers != list(range(1, len(sections) + 1)):
        raise PolicyFormatError(f"{source_uri}: sections must be numbered 1..N in order, got {numbers}")

    return ParsedPolicy(
        doc_key=header["doc_key"],
        version=version,
        title=header["title"],
        effective_from=effective_from,
        effective_to=effective_to,
        source_uri=source_uri,
        content_hash=content_hash,
        sections=tuple(sections),
    )


def validate_versions(policies: list[ParsedPolicy]) -> None:
    """Versions of one document must not overlap in time, or 'which one applies?' is ambiguous."""
    by_key: dict[str, list[ParsedPolicy]] = {}
    for p in policies:
        by_key.setdefault(p.doc_key, []).append(p)

    for key, versions in by_key.items():
        numbers = [p.version for p in versions]
        if len(numbers) != len(set(numbers)):
            raise PolicyFormatError(f"{key}: duplicate version numbers")
        ordered = sorted(versions, key=lambda p: p.effective_from)
        for earlier, later in zip(ordered, ordered[1:]):
            if earlier.effective_to is None or earlier.effective_to >= later.effective_from:
                raise PolicyFormatError(
                    f"{key}: v{earlier.version} and v{later.version} overlap in time. "
                    f"Give v{earlier.version} an effective_to before {later.effective_from}."
                )


def load_policy_directory(directory: Path) -> list[ParsedPolicy]:
    files = sorted(Path(directory).glob("*.md"))
    if not files:
        raise PolicyFormatError(f"no .md policy files found in {directory}")
    policies = [parse_policy_text(f.read_text(encoding="utf-8"), f.as_posix()) for f in files]
    validate_versions(policies)
    return policies