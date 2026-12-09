
from dataclasses import dataclass, field

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.db.policy_models import EMBEDDING_DIM, PolicyChunk, PolicyDocument
from app.policies.embeddings import Embedder
from app.policies.loader import ParsedPolicy


class PolicyChangedError(Exception):
    """A published policy version was edited. Versions are meant to be immutable."""


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    reembedded: list[str] = field(default_factory=list)
    replaced: list[str] = field(default_factory=list)


def _label(p: ParsedPolicy) -> str:
    return f"{p.doc_key} v{p.version}"


def _embedding_text(p: ParsedPolicy, section) -> str:
    # The heading gives the model context that the bare section text lacks.
    return f"{p.title} - {section.title}\n{section.content}"


def _write_chunks(session: Session, doc: PolicyDocument, p: ParsedPolicy, embedder: Embedder) -> None:
    vectors = embedder.embed([_embedding_text(p, s) for s in p.sections])
    for section, vector in zip(p.sections, vectors):
        session.add(
            PolicyChunk(
                document_id=doc.id,
                section_number=section.number,
                section_title=section.title,
                citation=p.citation(section.number),
                content=section.content,
                embedding=vector,
                meta={
                    "doc_key": p.doc_key,
                    "version": p.version,
                    "section_title": section.title,
                    "embedding_model": embedder.model_name,
                    "embedding_dim": embedder.dim,
                },
            )
        )
    session.flush()


def ingest_policies(
    session: Session,
    policies: list[ParsedPolicy],
    embedder: Embedder,
    *,
    force: bool = False,
) -> IngestReport:
    """Idempotent. The caller commits (or rolls back)."""
    if embedder.dim != EMBEDDING_DIM:
        raise ValueError(
            f"Embedder dimension {embedder.dim} does not match the database column ({EMBEDDING_DIM})."
        )

    report = IngestReport()
    for p in policies:
        existing = session.scalar(
            select(PolicyDocument).where(
                PolicyDocument.doc_key == p.doc_key, PolicyDocument.version == p.version
            )
        )

        if existing is None:
            doc = PolicyDocument(
                doc_key=p.doc_key,
                version=p.version,
                title=p.title,
                effective_from=p.effective_from,
                effective_to=p.effective_to,
                source_uri=p.source_uri,
                content_hash=p.content_hash,
            )
            session.add(doc)
            session.flush()
            _write_chunks(session, doc, p, embedder)
            report.added.append(_label(p))
            continue

        if existing.content_hash == p.content_hash:
            models = {
                m["embedding_model"]
                for m in session.scalars(
                    select(PolicyChunk.meta).where(PolicyChunk.document_id == existing.id)
                )
            }
            if models == {embedder.model_name}:
                report.unchanged.append(_label(p))
                continue
            # Same text, different embedding model: old vectors are not comparable. Re-embed.
            session.execute(delete(PolicyChunk).where(PolicyChunk.document_id == existing.id))
            _write_chunks(session, existing, p, embedder)
            report.reembedded.append(_label(p))
            continue

        if not force:
            raise PolicyChangedError(
                f"{_label(p)} was edited after it was ingested. Published versions are immutable: "
                f"create version {p.version + 1} instead (or use --force in development)."
            )
        existing.title = p.title
        existing.effective_from = p.effective_from
        existing.effective_to = p.effective_to
        existing.source_uri = p.source_uri
        existing.content_hash = p.content_hash
        session.execute(delete(PolicyChunk).where(PolicyChunk.document_id == existing.id))
        _write_chunks(session, existing, p, embedder)
        report.replaced.append(_label(p))

    return report
