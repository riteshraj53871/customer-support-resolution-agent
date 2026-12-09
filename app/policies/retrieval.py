
from dataclasses import dataclass
from datetime import date

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.db.policy_models import PolicyChunk, PolicyDocument
from app.policies.embeddings import Embedder


@dataclass(frozen=True)
class PolicyPassage:
    citation: str
    doc_key: str
    version: int
    doc_title: str
    section_number: int
    section_title: str
    content: str
    similarity: float  # for ranking and debugging ONLY. Never proof that a rule applies.
    effective_from: date
    effective_to: date | None


def active_versions(session: Session, as_of: date | None = None) -> dict[str, int]:
    """Which version of each policy document is in force on this date?"""
    as_of = as_of or date.today()
    rows = session.execute(
        select(PolicyDocument.doc_key, PolicyDocument.version).where(
            PolicyDocument.effective_from <= as_of,
            or_(PolicyDocument.effective_to.is_(None), PolicyDocument.effective_to >= as_of),
        )
    ).all()
    return {key: version for key, version in rows}


def search_policy(
    session: Session,
    query: str,
    embedder: Embedder,
    *,
    as_of: date | None = None,
    doc_keys: list[str] | None = None,
    top_k: int = 4,
) -> list[PolicyPassage]:
    """Semantic search restricted to policy versions in force on `as_of`.

    An EMPTY result means no applicable policy was found. The caller must escalate
    instead of inventing eligibility.
    """
    as_of = as_of or date.today()
    query_vector = embedder.embed([query])[0]
    distance = PolicyChunk.embedding.cosine_distance(query_vector)

    stmt = (
        select(PolicyChunk, PolicyDocument, distance.label("distance"))
        .join(PolicyDocument, PolicyChunk.document_id == PolicyDocument.id)
        .where(
            PolicyDocument.effective_from <= as_of,
            or_(PolicyDocument.effective_to.is_(None), PolicyDocument.effective_to >= as_of),
            # Vectors from different models are not comparable, so never mix them.
            PolicyChunk.meta["embedding_model"].astext == embedder.model_name,
        )
    )
    if doc_keys:
        stmt = stmt.where(PolicyDocument.doc_key.in_(doc_keys))
    stmt = stmt.order_by(distance).limit(top_k)

    return [
        PolicyPassage(
            citation=chunk.citation,
            doc_key=doc.doc_key,
            version=doc.version,
            doc_title=doc.title,
            section_number=chunk.section_number,
            section_title=chunk.section_title,
            content=chunk.content,
            similarity=round(1.0 - float(dist), 4),
            effective_from=doc.effective_from,
            effective_to=doc.effective_to,
        )
        for chunk, doc, dist in session.execute(stmt).all()
    ]