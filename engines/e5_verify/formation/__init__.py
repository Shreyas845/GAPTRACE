"""Gap formation (stub): one candidate gap per gap-source paper. An author-stated gap
stays a candidate until verified (CLAUDE.md 2.1 rule 5)."""

from collections.abc import Mapping, Sequence

from contracts import EvidenceRecord, GapObject, PaperRecord, PaperRole
from contracts.enums import EvidenceType
from contracts.enums import PaperRole as Role
from contracts.ids import gap_id
from engines.common import EngineContext

ENGINE = "e5_verify"
VERSION = "0.1.0-stub"
FORMATION_VERSION = "formation-0.1-stub"
GAP_TYPES = {EvidenceType.LIMITATION.value, EvidenceType.FUTURE_WORK.value,
             EvidenceType.GAP_EXPLICIT.value, EvidenceType.GAP_IMPLICIT.value}
MIN_STATEMENT_WORDS = 8


def form_gaps(ctx: EngineContext, evidence: Sequence[EvidenceRecord],
              papers: Mapping[str, PaperRecord], roles: Sequence[PaperRole]) -> list[GapObject]:
    sources = sorted({r.paper_id for r in roles if r.role == Role.GAP_SOURCE.value})
    gaps = []
    for pid in sources:
        members = sorted(
            (e for e in evidence if e.paper_id == pid and e.evidence_type in GAP_TYPES),
            key=lambda e: e.char_start)
        if not members:
            continue
        statement = members[0].quote
        specific = len(statement.split()) >= MIN_STATEMENT_WORDS
        paper = papers[pid]
        gaps.append(GapObject(
            gap_id=gap_id([e.evidence_id for e in members], FORMATION_VERSION),
            statement=statement, evidence_ids=[e.evidence_id for e in members],
            source_paper_ids=[pid], t0=paper.first_version_date or paper.published_date,
            specificity_ok=specific, corroboration_count=len(members), eligible=specific,
            eligibility_reason="specific statement" if specific else "statement too short",
            version=1, **ctx.prov(ENGINE, VERSION, stub=True)))
    return gaps
