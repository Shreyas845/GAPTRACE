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

    def prov(self, engine: str, version: str) -> dict[str, Any]:
        return stamp(run_id=self.run_id, producer=producer_name(engine, version),
                     is_mock=self.is_mock, now=self.clock())
