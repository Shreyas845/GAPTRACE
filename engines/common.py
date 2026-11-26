"""What every engine receives from the orchestrator: run identity and provenance."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from contracts import ClosureCondition
from contracts.enums import ConditionReview
from contracts.ids import condition_id
from core.config import DepthProfile
from core.provenance import producer_name, stamp, utc_now


@dataclass(frozen=True)
class EngineContext:
    run_id: str
    as_of: date
    is_mock: bool
    profile: DepthProfile
    corpus_snapshot_id: str
    clock: Callable[[], datetime] = utc_now

    def prov(self, engine: str, version: str, *, stub: bool = False) -> dict[str, Any]:
        """Provenance fields. Output of a stub engine is always flagged is_mock, even in a run
        whose other engines are real, so it can never reach a report or an evaluation."""
        return stamp(run_id=self.run_id, producer=producer_name(engine, version),
                     is_mock=self.is_mock or stub, now=self.clock())


class ConditionsNotFrozen(RuntimeError):
    """Closure retrieval was asked for a gap whose conditions are not frozen (Addendum 4 D4)."""


def assert_frozen_for_retrieval(gap_id: str, conditions: Sequence[ClosureCondition]) -> None:
    """D4: closure retrieval for a gap needs at least one condition, every one FROZEN with a
    timestamp, belonging to the gap, and with an ID that still matches its content."""
    if not conditions:
        raise ConditionsNotFrozen(f"{gap_id}: no frozen conditions")
    for c in conditions:
        if c.gap_id != gap_id:
            raise ConditionsNotFrozen(f"{c.condition_id} belongs to {c.gap_id}, not {gap_id}")
        if c.review_state != ConditionReview.FROZEN.value or c.frozen_at is None:
            raise ConditionsNotFrozen(f"{c.condition_id} is {c.review_state}, not FROZEN")
        if c.condition_id != condition_id(c.gap_id, c.text, c.version):
            raise ConditionsNotFrozen(f"{c.condition_id} does not match its text (edited?)")
