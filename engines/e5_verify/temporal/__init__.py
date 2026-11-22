"""Temporal filter: only evidence made available after the gap's t0 and on or before
the as-of date can count toward closing it."""

from collections.abc import Iterable, Mapping
from datetime import date

from contracts import EvidenceRecord, GapObject, PaperRecord, RetrievalHit
from contracts.enums import EvidenceType


def paper_date(paper: PaperRecord) -> date | None:
    return paper.first_version_date or paper.published_date


def candidate_evidence(gap: GapObject, condition_id: str, as_of: date,
                       evidence: Iterable[EvidenceRecord], hits: Iterable[RetrievalHit],
                       query_conditions: Mapping[str, str],
                       papers: Mapping[str, PaperRecord]) -> list[EvidenceRecord]:
    hit_chunks = {h.chunk_id for h in hits if query_conditions.get(h.query_id) == condition_id}
    out = []
    for e in evidence:
        when = paper_date(papers[e.paper_id])
        if (e.evidence_type == EvidenceType.RESULT.value and e.chunk_id in hit_chunks
                and when is not None and gap.t0 is not None and gap.t0 < when <= as_of
                and e.paper_id not in gap.source_paper_ids):
            out.append(e)
    return sorted(out, key=lambda e: e.evidence_id)
