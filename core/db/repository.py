"""Insert and load contracts. There is deliberately no update or delete path here.

Inserts use `ON CONFLICT DO NOTHING` on the deterministic IDs (or the record hash of
append-only tables), so re-inserting a record is idempotent.
"""

from collections.abc import Callable, Iterable
from datetime import date, datetime
from typing import Any

from sqlalchemy import event, inspect, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from contracts import BaseContract
from core.db.base import Base
from core.db.models import CONTRACT_MODELS, RunRow
from core.provenance import check_provenance, record_hash


class AppendOnlyViolation(RuntimeError):
    pass


@event.listens_for(Session, "before_flush")
def _forbid_append_only_changes(session: Session, flush_context: Any, instances: Any) -> None:
    for obj in session.deleted:
        if getattr(type(obj), "__append_only__", False):
            raise AppendOnlyViolation(f"{type(obj).__tablename__} is append-only; delete refused")
    for obj in session.dirty:
        if getattr(type(obj), "__append_only__", False) and session.is_modified(obj):
            raise AppendOnlyViolation(f"{type(obj).__tablename__} is append-only; update refused")


def model_for(contract_type: type[BaseContract]) -> type[Base]:
    try:
        return CONTRACT_MODELS[contract_type]
    except KeyError:
        raise TypeError(f"No table for contract {contract_type.__name__}") from None


def _row_values(record: BaseContract) -> dict[str, Any]:
    model = model_for(type(record))
    python_values = record.model_dump(mode="python")
    json_values = record.model_dump(mode="json")
    columns = inspect(model).columns
    values = {name: json_values[name] if isinstance(columns[name].type, JSONB)
              else python_values[name] for name in type(record).model_fields}
    if getattr(model, "__append_only__", False):
        values["record_hash"] = record_hash(record)
    return values


def insert(session: Session, record: BaseContract) -> bool:
    """Insert one record. Returns False when an identical record already exists."""
    check_provenance(record)
    model = model_for(type(record))
    primary_key = list(inspect(model).primary_key)
    stmt = (pg_insert(model).values(**_row_values(record)).on_conflict_do_nothing()
            .returning(*primary_key))
    return session.execute(stmt).first() is not None


def insert_many(session: Session, records: Iterable[BaseContract], batch_size: int = 500,
                extra_values: dict[str, Any] | None = None,
                row_extras: Callable[[BaseContract], dict[str, Any]] | None = None) -> int:
    """Insert records in batches per contract type; returns how many rows were new.
    `extra_values` fills non-contract columns (e.g. chunks.parser_version) on every row;
    `row_extras` fills them per record (e.g. evidence_records.case_folded)."""
    by_type: dict[type[BaseContract], list[BaseContract]] = {}
    for record in records:
        check_provenance(record)
        by_type.setdefault(type(record), []).append(record)
    inserted = 0
    for contract_type, group in by_type.items():
        model = model_for(contract_type)
        primary_key = list(inspect(model).primary_key)
        for start in range(0, len(group), batch_size):
            rows = [{**_row_values(r), **(extra_values or {}),
                     **(row_extras(r) if row_extras else {})}
                    for r in group[start:start + batch_size]]
            stmt = (pg_insert(model).values(rows).on_conflict_do_nothing()
                    .returning(*primary_key))
            inserted += len(session.execute(stmt).all())
    return inserted


def _validate[T: BaseContract](contract_type: type[T], row: Any) -> T:
    return contract_type.model_validate(
        {name: getattr(row, name) for name in contract_type.model_fields})


def load[T: BaseContract](session: Session, contract_type: type[T],
                          **filters: Any) -> list[T]:
    model = model_for(contract_type)
    query = select(model).filter_by(**filters)
    order = model.row_id if hasattr(model, "row_id") else model.created_at  # type: ignore[attr-defined]
    return [_validate(contract_type, row) for row in session.scalars(query.order_by(order)).all()]


def load_in[T: BaseContract](session: Session, contract_type: type[T], column: str,
                             values: Iterable[str]) -> list[T]:
    """Records whose `column` is one of `values` (unordered)."""
    wanted = list(dict.fromkeys(values))
    if not wanted:
        return []
    model = model_for(contract_type)
    query = select(model).where(getattr(model, column).in_(wanted))
    return [_validate(contract_type, row) for row in session.scalars(query).all()]


def save_run_summary(session: Session, *, run_id: str, started_at: datetime,
                     finished_at: datetime | None, status: str, summary: dict[str, Any]) -> None:
    """Write the `runs` row (the one mutable table: a run moves from started to finished)."""
    values = {
        "run_id": run_id, "started_at": started_at, "finished_at": finished_at,
        "status": status, "profile": summary["profile"]["name"],
        "as_of_date": date.fromisoformat(summary["as_of_date"]),
        "corpus_snapshot_id": summary["corpus_snapshot_id"],
        "config_hash": summary["config_hash"], "model_ids": summary["model_ids"],
        "prompt_versions": summary["prompt_versions"], "summary": summary,
        "is_mock": summary["is_mock"],
    }
    stmt = pg_insert(RunRow).values(**values)
    stmt = stmt.on_conflict_do_update(
        index_elements=[RunRow.run_id],
        set_={k: stmt.excluded[k] for k in values if k != "run_id"})
    session.execute(stmt)
