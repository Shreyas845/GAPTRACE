"""Gap formation (Phase 4A, Part A). An author-stated gap stays a candidate until verified
(CLAUDE.md 2.1 rule 5); nothing here assigns a status.

form_gaps(): verified GAP_SOURCE evidence of each source paper becomes gaps. Candidates of
one paper whose words overlap strongly (token Jaccard >= MERGE_JACCARD) merge into one gap
with all their evidence. The statement is the quote for explicit gaps and the restatement
for implicit ones; t0 is the source paper's available_date (Addendum 4 D2).

gap_from_quote(): one gap from a given quote (a dev gold row's gap quote, Part A2). The
quote is located in the paper's canonical text with the D3 matcher; when it is found the
gap has a verified evidence record, otherwise the gap is formed without evidence and marked
ineligible, so no conclusion can rest on it.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from contracts import Chunk, EvidenceRecord, GapObject, PaperRecord, PaperRole
from contracts.enums import EvidenceType
from contracts.enums import PaperRole as Role
from contracts.ids import evidence_id, gap_id
from engines.common import EngineContext
from engines.e4_evidence.quotes import MATCHER_VERSION, locate_quote_match

ENGINE = "e5_verify"
VERSION = "0.4.0"
FORMATION_VERSION = "formation-1"
QUOTE_EXTRACTOR = f"gap-quote/v1+{MATCHER_VERSION}"
GAP_TYPES = {EvidenceType.LIMITATION.value, EvidenceType.FUTURE_WORK.value,
             EvidenceType.GAP_EXPLICIT.value, EvidenceType.GAP_IMPLICIT.value}
MIN_STATEMENT_WORDS = 8
MERGE_JACCARD = 0.6
_WORD = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def jaccard(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / len(ta | tb) if ta | tb else 0.0


def _statement(e: EvidenceRecord) -> str:
    implicit = e.evidence_type == EvidenceType.GAP_IMPLICIT.value
    return (e.rationale or e.quote) if implicit else e.quote


def _t0(paper: PaperRecord, available: date | None) -> date | None:
    return available or paper.first_version_date or paper.published_date


def _gap(ctx: EngineContext, members: Sequence[EvidenceRecord], statement: str,
         source: PaperRecord, t0: date | None, *, key_ids: Sequence[str] | None = None,
         reason_override: str | None = None) -> GapObject:
    words = len(statement.split())
    specific = words >= MIN_STATEMENT_WORDS
    if reason_override:
        eligible, reason = False, reason_override
    elif not specific:
        eligible, reason = False, f"statement has {words} words (< {MIN_STATEMENT_WORDS})"
    elif t0 is None:
        eligible, reason = False, "source paper has no available date"
    else:
        eligible, reason = True, f"specific statement with t0 ({FORMATION_VERSION})"
    ids = [e.evidence_id for e in members]
    return GapObject(
        gap_id=gap_id(list(key_ids if key_ids is not None else ids), FORMATION_VERSION),
        statement=statement, evidence_ids=ids, source_paper_ids=[source.paper_id], t0=t0,
        specificity_ok=specific, corroboration_count=len(members), eligible=eligible,
        eligibility_reason=reason, version=1, **ctx.prov(ENGINE, VERSION))


def form_gaps(ctx: EngineContext, evidence: Sequence[EvidenceRecord],
              papers: Mapping[str, PaperRecord], roles: Sequence[PaperRole], *,
              available_dates: Mapping[str, date | None] | None = None) -> list[GapObject]:
    dates = available_dates or {}
    sources = sorted({r.paper_id for r in roles if r.role == Role.GAP_SOURCE.value})
    gaps: list[GapObject] = []
    for pid in sources:
        candidates = sorted(
            (e for e in evidence if e.paper_id == pid and e.quote_verified
             and e.evidence_type in GAP_TYPES),
            key=lambda e: (e.char_start, e.evidence_id))
        clusters: list[list[EvidenceRecord]] = []
        for e in candidates:
            home = next((c for c in clusters
                         if jaccard(_statement(c[0]), _statement(e)) >= MERGE_JACCARD), None)
            if home is None:
                clusters.append([e])
            else:
                home.append(e)
        for members in clusters:
            gaps.append(_gap(ctx, members, _statement(members[0]), papers[pid],
                             _t0(papers[pid], dates.get(pid))))
    return gaps


@dataclass(frozen=True)
class QuoteGap:
    gap: GapObject
    evidence: EvidenceRecord | None
    case_folded: bool = False


def gap_from_quote(ctx: EngineContext, paper: PaperRecord, chunks: Sequence[Chunk],
                   text_of: Callable[[str], str | None], quote: str, *, t0: date | None,
                   origin: str) -> QuoteGap:
    """A gap whose statement is `quote`, verified against the paper's canonical text."""
    for document_id in dict.fromkeys(c.document_id for c in chunks):
        canonical = text_of(document_id)
        found = locate_quote_match(canonical, quote) if canonical else None
        if canonical is None or found is None:
            continue
        start, end = found.start, found.end
        owner = next((c for c in chunks if c.document_id == document_id
                      and c.char_start <= start < c.char_end), None)
        if owner is None:
            continue
        kind = EvidenceType.GAP_EXPLICIT.value
        record = EvidenceRecord(
            evidence_id=evidence_id(owner.chunk_id, kind, start, end, QUOTE_EXTRACTOR),
            paper_id=paper.paper_id, chunk_id=owner.chunk_id, evidence_type=kind,
            quote=canonical[start:end], char_start=start, char_end=end, quote_verified=True,
            abstract_only=all(c.section and c.section.lower().startswith("abstract")
                              for c in chunks),
            rationale=None, extractor_version=QUOTE_EXTRACTOR, confidence=1.0,
            **ctx.prov(ENGINE, VERSION))
        return QuoteGap(_gap(ctx, [record], record.quote, paper, t0), record,
                        found.case_folded)
    digest = hashlib.sha256(" ".join(quote.split()).encode("utf-8")).hexdigest()[:16]
    pseudo = f"quote:{paper.paper_id}:{digest}"
    return QuoteGap(_gap(ctx, [], quote, paper, t0, key_ids=[pseudo],
                         reason_override="source quote not found in canonical text"), None)
