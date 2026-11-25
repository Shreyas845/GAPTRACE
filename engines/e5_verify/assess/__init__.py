"""Condition assessment. NLI scores are recorded as features; the state comes from a
deterministic, versioned rule. Phase 1 stub rule never returns MET (DECISIONS D-061)."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from adapters.nli import NLIModel
from contracts import ClosureCondition, ConditionAssessment, EvidenceRecord
from contracts.enums import ConditionState, EvidenceAdequacy, EvidenceStrength
from engines.common import EngineContext

ENGINE = "e5_verify"
VERSION = "0.1.0-stub"
RULE_VERSION = "assess-0.1-stub"


@dataclass(frozen=True)
class AssessDecision:
    state: ConditionState
    adequacy: EvidenceAdequacy
    evidence_strength: EvidenceStrength
    reason_codes: list[str] = field(default_factory=list)


def assess_condition_state(*, evidence_count: int, any_full_text: bool) -> AssessDecision:
    if evidence_count == 0:
        return AssessDecision(ConditionState.UNDETERMINED, EvidenceAdequacy.INSUFFICIENT,
                              EvidenceStrength.PROPOSED, ["NO_CANDIDATE_EVIDENCE"])
    adequacy = (EvidenceAdequacy.WEAK if evidence_count == 1 else
                EvidenceAdequacy.MODERATE if evidence_count == 2 else EvidenceAdequacy.STRONG)
    strength = EvidenceStrength.DEMONSTRATED if any_full_text else EvidenceStrength.CLAIMED
    return AssessDecision(ConditionState.PARTLY_MET, adequacy, strength,
                          ["STUB_RULE_NEVER_MET"])


def assess_condition(ctx: EngineContext, condition: ClosureCondition,
                     candidates: Sequence[EvidenceRecord], nli: NLIModel) -> ConditionAssessment:
    scores = nli.predict([(e.quote, condition.text) for e in candidates])
    decision = assess_condition_state(evidence_count=len(candidates),
                                      any_full_text=any(not e.abstract_only for e in candidates))
    return ConditionAssessment(
        condition_id=condition.condition_id, as_of=ctx.as_of, state=decision.state,
        adequacy=decision.adequacy, evidence_strength=decision.evidence_strength,
        support_ids=[e.evidence_id for e in candidates], counter_ids=[],
        nli_scores={e.evidence_id: round(s.entailment, 6)
                    for e, s in zip(candidates, scores, strict=True)},
        reason_codes=decision.reason_codes, rule_version=RULE_VERSION,
        **ctx.prov(ENGINE, VERSION, stub=True))
