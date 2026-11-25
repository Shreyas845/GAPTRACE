"""Closure conditions (stub): one required condition per gap, frozen and timestamped
before any closure-candidate retrieval (CLAUDE.md 2.1 rule 10). The condition text
never copies the gap sentence (addendum A2). The validator arrives in Phase 4."""

from collections.abc import Sequence

from contracts import ClosureCondition, GapObject
from contracts.enums import ConditionReview
from contracts.ids import condition_id
from engines.common import EngineContext

ENGINE = "e5_verify"
VERSION = "0.1.0-stub"
CONDITION_VERSION = 1


def draft_and_freeze(ctx: EngineContext, gaps: Sequence[GapObject]) -> list[ClosureCondition]:
    conditions = []
    for gap in gaps:
        text = (f"A study made available after {gap.t0} reports a measured result that "
                f"resolves the limitation recorded in gap {gap.gap_id}.")
        prov = ctx.prov(ENGINE, VERSION, stub=True)
        conditions.append(ClosureCondition(
            condition_id=condition_id(gap.gap_id, text, CONDITION_VERSION), gap_id=gap.gap_id,
            text=text, scope="as stated in the source paper", metric="any reported metric",
            required=True, review_state=ConditionReview.FROZEN, frozen_at=prov["created_at"],
            version=CONDITION_VERSION, **prov))
    return conditions
