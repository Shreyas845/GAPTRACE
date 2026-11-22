"""Deterministic gap-status aggregation: the only place a gap status is assigned
(CLAUDE.md 2.1 rule 11). Phase 1 stub (DECISIONS D-061); the Phase 4 truth table
replaces it."""

from collections.abc import Sequence

from contracts import ClosureCondition, ConditionAssessment
from contracts.enums import ConditionState, EvidenceAdequacy, GapStatus

RULE_VERSION = "aggregate-0.1-stub"

_ADEQUATE = {EvidenceAdequacy.STRONG.value, EvidenceAdequacy.MODERATE.value}


def aggregate_gap_status(conditions: Sequence[ClosureCondition],
                         assessments: Sequence[ConditionAssessment]) -> GapStatus:
    required = [c for c in conditions if c.required] or list(conditions)
    latest = {a.condition_id: a for a in assessments}
    found = [latest.get(c.condition_id) for c in required]
    if not required or any(a is None for a in found):
        return GapStatus.UNDETERMINED
    decided = [a for a in found if a is not None]
    states = {a.state for a in decided}
    if ConditionState.UNDETERMINED.value in states:
        return GapStatus.UNDETERMINED
    if states == {ConditionState.MET.value}:
        return GapStatus.CLOSED
    if states & {ConditionState.MET.value, ConditionState.PARTLY_MET.value}:
        return GapStatus.PARTIALLY_ADDRESSED
    if all(a.adequacy in _ADEQUATE for a in decided):
        return GapStatus.OPEN
    return GapStatus.UNDETERMINED
