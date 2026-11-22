"""Provenance fields carried by every stored record (docs/PLAN.md section 4)."""

from datetime import UTC, datetime
from typing import Any

from contracts import BaseContract


class ProvenanceError(ValueError):
    pass


def utc_now() -> datetime:
    return datetime.now(UTC)


def producer_name(engine: str, version: str) -> str:
    return f"{engine}@{version}"


def stamp(*, run_id: str, producer: str, is_mock: bool,
          now: datetime | None = None) -> dict[str, Any]:
    return {"run_id": run_id, "producer": producer, "created_at": now or utc_now(),
            "is_mock": is_mock}


def check_provenance(record: BaseContract) -> None:
    name = type(record).__name__
    if not record.run_id:
        raise ProvenanceError(f"{name} has no run_id; every stored record carries one")
    engine, sep, version = record.producer.partition("@")
    if not (engine and sep and version):
        raise ProvenanceError(f"{name}.producer must be 'engine@version', got {record.producer!r}")
    if record.created_at.tzinfo is None:
        raise ProvenanceError(f"{name}.created_at must be timezone-aware")
