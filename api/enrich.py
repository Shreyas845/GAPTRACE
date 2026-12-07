"""Additive, read-only report fields for the UI (D-185; docs/UI_DESIGN.md P-UI-1, P-UI-2).

`gap_timeline` gives, for each CLOSED or PARTIALLY_ADDRESSED gap, the closing paper and the
latest stored verdict (same rule version) dated before it. `passages` gives, for each quote
in the report, the stored chunk around it with its section and the quote's offsets inside
that chunk. Nothing here assigns a status or a condition state: every value is read from
stored records, and a value that cannot be read is null with a note. The engines, rules and
the existing report fields are unchanged.

Closing paper (display only): for each MET or PARTLY_MET condition, the earliest available
supporting paper; the closing paper is the latest of those, the date from which every met
condition had stored support. Available date = first version date, else published date
(D-077), as in `engines.e2_corpus.retrieval.available_date`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Protocol

ENRICH_VERSION = "ui-enrich/1"
CLOSING_STATUSES = ("CLOSED", "PARTIALLY_ADDRESSED")
MET_STATES = ("MET", "PARTLY_MET")
NOT_CLOSING = "Only CLOSED or PARTIALLY_ADDRESSED gaps have a closing paper."


@dataclass(frozen=True)
class ChunkInfo:
    chunk_id: str
    section: str | None
    char_start: int
    text: str


@dataclass(frozen=True)
class StoredVerdict:
    gap_id: str
    as_of: date
    status: str
    rule_version: str
    created_at: datetime


class RecordStore(Protocol):
    def chunks(self, ids: list[str]) -> dict[str, ChunkInfo]: ...
    def available_dates(self, paper_ids: list[str]) -> dict[str, date | None]: ...
    def verdicts(self, gap_ids: list[str]) -> list[StoredVerdict]: ...


def _items(sections: Sequence[dict[str, Any]], title: str) -> list[dict[str, Any]]:
    for sec in sections:
        if sec.get("title") == title:
            return list(sec.get("items") or [])
    return []


def _evidence(sections: Sequence[dict[str, Any]]) -> Iterable[dict[str, Any]]:
    """Every quote the report cites: gap sources, condition support, alignment evidence."""
    for g in _items(sections, "Gap verdicts"):
        yield from g.get("source_quotes") or []
        for c in g.get("conditions") or []:
            yield from c.get("support") or []
    for a in _items(sections, "Alignment"):
        yield from a.get("evidence") or []


def _met_conditions(g: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for c in g.get("conditions") or [] if c.get("state") in MET_STATES]


def _support_papers(sections: Sequence[dict[str, Any]]) -> list[str]:
    ids = [e["paper_id"] for g in _items(sections, "Gap verdicts")
           if g.get("status") in CLOSING_STATUSES
           for c in _met_conditions(g) for e in c.get("support") or [] if e.get("paper_id")]
    return list(dict.fromkeys(ids))


def gap_timeline(gaps: Sequence[dict[str, Any]], dates: Mapping[str, date | None],
                 stored: Sequence[StoredVerdict]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for g in gaps:
        entry: dict[str, Any] = {"closing_paper": None, "basis_conditions": [],
                                 "status_before": None, "note": None}
        out[g["gap_id"]] = entry
        if g.get("status") not in CLOSING_STATUSES:
            entry["note"] = NOT_CLOSING
            continue
        firsts: list[tuple[date, dict[str, Any]]] = []
        for c in _met_conditions(g):
            dated = [(dates.get(e.get("paper_id", "")), e) for e in c.get("support") or []]
            if not dated or any(d is None for d, _ in dated):
                entry["note"] = (f"A supporting paper of {c.get('condition_id')} has no "
                                 "stored available date.")
                break
            firsts.append(min(((d, e) for d, e in dated if d is not None),
                              key=lambda x: (x[0], x[1].get("paper_id", ""))))
        if entry["note"] or not firsts:
            entry["note"] = entry["note"] or "No met condition has stored support."
            continue
        when, paper = max(firsts, key=lambda x: (x[0], x[1].get("paper_id", "")))
        entry["closing_paper"] = {"paper_id": paper.get("paper_id"),
                                  "title": paper.get("paper_title"),
                                  "available_date": when.isoformat()}
        entry["basis_conditions"] = [c.get("condition_id") for c in _met_conditions(g)]
        rule = g.get("rule_version")
        earlier = [v for v in stored if v.gap_id == g["gap_id"] and v.rule_version == rule
                   and v.as_of < when]
        if earlier:
            v = max(earlier, key=lambda v: (v.as_of, v.created_at))
            entry["status_before"] = {"status": v.status, "as_of": v.as_of.isoformat(),
                                      "rule_version": v.rule_version}
        else:
            entry["note"] = (f"No verdict under {rule} was stored for a date before "
                             f"{when.isoformat()}.")
    return out


def passages(sections: Sequence[dict[str, Any]], chunks: dict[str, ChunkInfo]
             ) -> dict[str, dict[str, Any] | None]:
    out: dict[str, dict[str, Any] | None] = {}
    for e in _evidence(sections):
        eid = e.get("evidence_id")
        if not eid or eid in out:
            continue
        chunk = chunks.get(e.get("chunk_id") or "")
        if chunk is None:
            out[eid] = None
            continue
        quote = e.get("quote") or ""
        start = (e.get("char_start") or 0) - chunk.char_start
        if not (quote and 0 <= start and chunk.text[start:start + len(quote)] == quote):
            start = chunk.text.find(quote) if quote else -1
        found = start >= 0
        out[eid] = {"chunk_id": chunk.chunk_id, "section": chunk.section, "text": chunk.text,
                    "quote_start": start if found else None,
                    "quote_end": start + len(quote) if found else None,
                    "quote_in_passage": found}
    return out


def empty(note: str) -> dict[str, Any]:
    return {"gap_timeline": {}, "passages": {},
            "enrichment": {"version": ENRICH_VERSION, "note": note}}


def enrich(sections: Sequence[dict[str, Any]], store: RecordStore) -> dict[str, Any]:
    chunk_ids = list(dict.fromkeys(e["chunk_id"] for e in _evidence(sections)
                                   if e.get("chunk_id")))
    gaps = _items(sections, "Gap verdicts")
    try:
        chunks = store.chunks(chunk_ids)
        dates = store.available_dates(_support_papers(sections))
        stored = store.verdicts([g["gap_id"] for g in gaps])
    except Exception as exc:  # noqa: BLE001 - the report itself is still served
        return empty(f"Stored records could not be read ({type(exc).__name__}).")
    return {"gap_timeline": gap_timeline(gaps, dates, stored),
            "passages": passages(sections, chunks),
            "enrichment": {"version": ENRICH_VERSION, "note": None}}


class DbRecordStore:
    """Read-only lookups in the Postgres store; mock records are excluded (5.2 rule 5)."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine

    def chunks(self, ids: list[str]) -> dict[str, ChunkInfo]:
        from sqlalchemy import select
        from sqlalchemy.orm import Session

        from core.db.models import ChunkRow

        if not ids:
            return {}
        with Session(self.engine) as s:
            rows = s.execute(select(ChunkRow.chunk_id, ChunkRow.section, ChunkRow.char_start,
                                    ChunkRow.text)
                             .where(ChunkRow.chunk_id.in_(ids), ChunkRow.is_mock.is_(False)))
            return {r.chunk_id: ChunkInfo(r.chunk_id, r.section, r.char_start, r.text)
                    for r in rows}

    def available_dates(self, paper_ids: list[str]) -> dict[str, date | None]:
        from sqlalchemy import select
        from sqlalchemy.orm import Session

        from core.db.models import PaperRecordRow

        if not paper_ids:
            return {}
        with Session(self.engine) as s:
            rows = s.execute(select(PaperRecordRow.paper_id, PaperRecordRow.first_version_date,
                                    PaperRecordRow.published_date)
                             .where(PaperRecordRow.paper_id.in_(paper_ids),
                                    PaperRecordRow.is_mock.is_(False)))
            return {r.paper_id: r.first_version_date or r.published_date for r in rows}

    def verdicts(self, gap_ids: list[str]) -> list[StoredVerdict]:
        from sqlalchemy import select
        from sqlalchemy.orm import Session

        from core.db.models import GapVerdictRow

        if not gap_ids:
            return []
        with Session(self.engine) as s:
            rows = s.execute(select(GapVerdictRow.gap_id, GapVerdictRow.as_of,
                                    GapVerdictRow.status, GapVerdictRow.rule_version,
                                    GapVerdictRow.created_at)
                             .where(GapVerdictRow.gap_id.in_(gap_ids),
                                    GapVerdictRow.is_mock.is_(False)))
            return [StoredVerdict(r.gap_id, r.as_of, r.status, r.rule_version, r.created_at)
                    for r in rows]
