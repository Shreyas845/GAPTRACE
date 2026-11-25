"""E6 idea alignment (stub). Similarity only ranks closest work; it never establishes
anticipation or novelty (CLAUDE.md 2.1 rule 4), so the stub reports
NONE_FOUND_IN_SCOPE. Real anticipation evidence arrives in Phase 5."""

from collections.abc import Sequence

from adapters.reranker import Reranker
from contracts import (
    ClaimAssessment,
    ClosureCondition,
    GapObject,
    GapVerdict,
    IdeaProfile,
    PaperRecord,
    PaperRole,
)
from contracts.enums import Anticipation, GapAlignment, GapOutcome, GapStatus
from contracts.enums import PaperRole as Role
from engines.common import EngineContext

ENGINE = "e6_align"
VERSION = "0.1.0-stub"
ALIGNMENT_THRESHOLD = 0.2
CLOSEST_WORK_LIMIT = 3


def _outcome(statuses: set[str]) -> GapOutcome:
    if statuses & {GapStatus.OPEN.value, GapStatus.PARTIALLY_ADDRESSED.value}:
        return GapOutcome.GROUNDED
    if GapStatus.CLOSED.value in statuses:
        return GapOutcome.TARGETS_ADDRESSED_PROBLEM
    return GapOutcome.UNANCHORED


def assess_claims(ctx: EngineContext, idea: IdeaProfile, gaps: Sequence[GapObject],
                  conditions: Sequence[ClosureCondition], verdicts: Sequence[GapVerdict],
                  papers: Sequence[PaperRecord], roles: Sequence[PaperRole],
                  reranker: Reranker) -> list[ClaimAssessment]:
    competitors = {r.paper_id for r in roles if r.role == Role.COMPETITOR.value}
    competitor_papers = [p for p in papers if p.paper_id in competitors]
    latest = {v.gap_id: v.status for v in verdicts}
    out = []
    for claim in idea.claims:
        closeness = reranker.score(claim.text, [p.title for p in competitor_papers])
        closest = [p.paper_id for p, _ in sorted(zip(competitor_papers, closeness, strict=True),
                                                 key=lambda t: -t[1])][:CLOSEST_WORK_LIMIT]
        gap_scores = reranker.score(claim.text, [g.statement for g in gaps])
        aligned = [g for g, s in zip(gaps, gap_scores, strict=True) if s >= ALIGNMENT_THRESHOLD]
        aligned_ids = {g.gap_id for g in aligned}
        out.append(ClaimAssessment(
            claim_id=claim.claim_id, anticipation=Anticipation.NONE_FOUND_IN_SCOPE,
            anticipating_paper_ids=[],
            gap_alignment=GapAlignment.DIRECT if aligned else GapAlignment.NONE_FOUND,
            aligned_condition_ids=[c.condition_id for c in conditions if c.gap_id in aligned_ids],
            gap_outcome=_outcome({latest[g] for g in aligned_ids if g in latest}),
            closest_work_ids=closest,
            search_scope=(f"{len(competitor_papers)} competitor paper(s) and {len(gaps)} gap(s) "
                          f"in corpus {ctx.corpus_snapshot_id} up to {ctx.as_of}"),
            **ctx.prov(ENGINE, VERSION, stub=True)))
    return out
