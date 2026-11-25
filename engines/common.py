"""What every engine receives from the orchestrator: run identity and provenance."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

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
