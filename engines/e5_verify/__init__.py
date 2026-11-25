"""E5 gap formation and verification. Gap statuses come only from
`engines.e5_verify.aggregate` (looked up at call time, so the rule module stays the
single source of statuses)."""

from collections.abc import Mapping, Sequence

from adapters.nli import NLIModel
from contracts import (
    ClosureCondition,
    ConditionAssessment,
    EvidenceRecord,
    GapObject,
    GapVerdict,
    PaperRecord,
    RetrievalHit,
)
from core.provenance import assessment_id
from engines.common import EngineContext
from engines.e5_verify import aggregate
from engines.e5_verify.assess import assess_condition
from engines.e5_verify.temporal import candidate_evidence

ENGINE = "e5_verify"
VERSION = "0.1.0-stub"


def verify_gaps(ctx: EngineContext, round_: int, gaps: Sequence[GapObject],
                conditions: Sequence[ClosureCondition], evidence: Sequence[EvidenceRecord],
                hits: Sequence[RetrievalHit], query_conditions: Mapping[str, str],
                papers: Mapping[str, PaperRecord],
                nli: NLIModel) -> tuple[list[ConditionAssessment], list[GapVerdict]]:
    assessments: list[ConditionAssessment] = []
    verdicts: list[GapVerdict] = []
    for gap in gaps:
        gap_conditions = [c for c in conditions if c.gap_id == gap.gap_id]
        gap_assessments = []
        passages = 0
        for condition in gap_conditions:
            candidates = candidate_evidence(gap, condition.condition_id, ctx.as_of, evidence,
                                            hits, query_conditions, papers)
            passages += len(candidates)
            gap_assessments.append(assess_condition(ctx, condition, candidates, nli))
        status = aggregate.aggregate_gap_status(gap_conditions, gap_assessments)
        notes = (f"corpus {ctx.corpus_snapshot_id}; {len(gap_conditions)} condition(s); "
                 f"{passages} dated candidate passage(s) after {round_} targeted round(s); "
                 f"profile {ctx.profile.name}; invalid-at-source check not run (Phase 4)")
        assessments += gap_assessments
        verdicts.append(GapVerdict(
            gap_id=gap.gap_id, as_of=ctx.as_of, status=status, invalid_at_source=False,
            assessment_ids=[assessment_id(a) for a in gap_assessments], search_rounds=round_,
            coverage_notes=notes, rule_version=aggregate.RULE_VERSION,
            **ctx.prov(ENGINE, VERSION, stub=True)))
    return assessments, verdicts
