"""Resolve and store available_date per paper (Addendum 4 D2, D-124).

Rows go to the append-only table `paper_available_dates`, keyed by (paper_id,
RESOLVER_VERSION). Stored paper records are never rewritten: a snapshot or pool that was
built with a resolver version reads its dates from this table, and older snapshots keep the
dates they were built with.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import date
from typing import Any

from sqlalchemy import Connection, Engine, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from adapters.http_client import HttpError
from adapters.scholarly.arxiv import ArxivClient
from core.db.models import PaperAvailableDateRow, PaperMetadataRow, PaperRecordRow
from core.provenance import utc_now
from engines.e2_corpus.dates import (
    RESOLVER_VERSION,
    AvailableDate,
    DateCandidate,
    arxiv_month_end,
    candidates_from_raw,
    resolve_available_date,
)


def _session(bind: Engine | Connection) -> Session:
    """A session on an engine, or inside a caller's transaction on a connection (tests)."""
    return Session(bind=bind, join_transaction_mode="create_savepoint")


def load_available_dates(engine: Engine | Connection, paper_ids: Sequence[str],
                         version: str = RESOLVER_VERSION,
                         ) -> dict[str, tuple[date | None, bool]]:
    """paper_id -> (available_date, date_suspect) for one resolver version."""
    if not paper_ids:
        return {}
    with _session(engine) as session:
        rows = session.execute(select(
            PaperAvailableDateRow.paper_id, PaperAvailableDateRow.available_date,
            PaperAvailableDateRow.date_suspect).where(
            PaperAvailableDateRow.paper_id.in_(list(paper_ids)),
            PaperAvailableDateRow.resolver_version == version)).all()
    return {pid: (value, suspect) for pid, value, suspect in rows}


def resolve_dates(engine: Engine | Connection, paper_ids: Sequence[str],
                  arxiv: ArxivClient | None, *, today: date, run_id: str) -> dict[str, Any]:
    """Resolve and store available_date for papers that have no row for this resolver
    version yet. Returns counts and the papers whose date moved earlier."""
    counts: Counter[str] = Counter()
    have = set(load_available_dates(engine, paper_ids))
    todo = [p for p in dict.fromkeys(paper_ids) if p not in have]
    counts["already_resolved"] = len(paper_ids) - len(todo)
    if not todo:
        return {"counts": dict(counts), "moved_earlier": [], "errors": []}
    with _session(engine) as session:
        rows = session.execute(
            select(PaperRecordRow, PaperMetadataRow)
            .outerjoin(PaperMetadataRow, PaperMetadataRow.paper_id == PaperRecordRow.paper_id)
            .where(PaperRecordRow.paper_id.in_(todo))).all()
    errors: list[str] = []
    entries: dict[str, Any] = {}
    arxiv_ids = [r.arxiv_id for r, _ in rows if r.arxiv_id]
    if arxiv is not None and arxiv_ids:
        try:
            entries = arxiv.by_ids(arxiv_ids)
        except HttpError as exc:
            errors.append(f"arxiv: {exc}")
            counts["arxiv_errors"] += 1
    resolved: list[dict[str, Any]] = []
    moved: list[dict[str, Any]] = []
    for record, meta in rows:
        suspect = bool(meta and meta.date_suspect)
        candidates = candidates_from_raw(meta.raw if meta else [], suspect=suspect)
        for source, value in (("record.first_version_date", record.first_version_date),
                              ("record.published_date", record.published_date)):
            if value:
                candidates.append(DateCandidate(source, value, suspect))
        entry = entries.get(record.arxiv_id) if record.arxiv_id else None
        if entry is not None and entry.first_version_date:
            candidates.append(DateCandidate("arxiv.v1", entry.first_version_date))
            counts["arxiv_v1"] += 1
        elif (month_end := arxiv_month_end(record.arxiv_id)) is not None:
            candidates.append(DateCandidate("arxiv.id_month_end", month_end))
            counts["arxiv_id_month_end"] += 1
        result: AvailableDate = resolve_available_date(list(dict.fromkeys(candidates)),
                                                       today=today)
        legacy = record.first_version_date or record.published_date
        if result.value and legacy and result.value < legacy:
            counts["moved_earlier"] += 1
            moved.append({"paper_id": record.paper_id, "title": record.title,
                          "before": legacy.isoformat(), "after": result.value.isoformat(),
                          "source": result.source})
        counts["suspect"] += int(result.date_suspect)
        counts["undated"] += int(result.value is None)
        resolved.append({"paper_id": record.paper_id, "resolver_version": RESOLVER_VERSION,
                         "available_date": result.value, "source": result.source,
                         "date_suspect": result.date_suspect,
                         "candidates": result.candidates_json(), "created_at": utc_now(),
                         "run_id": run_id})
    if resolved:
        with _session(engine) as session, session.begin():
            for start in range(0, len(resolved), 500):
                session.execute(pg_insert(PaperAvailableDateRow).values(
                    resolved[start:start + 500]).on_conflict_do_nothing())
    counts["resolved_now"] = len(resolved)
    return {"counts": dict(sorted(counts.items())), "moved_earlier": moved, "errors": errors}
