"""available_date (Addendum 4 D2): the earliest trustworthy date a paper was public.

Candidates are the arXiv v1 submission date and every provider publication date. A suspect
date (flagged at build time, later than today, or a January 1 year-only placeholder when a
later date of the same year exists) never wins over a trustworthy one, so a
venue date later than the arXiv date never wins and a bad future date cannot hide a paper.
When the arXiv API gives no v1 date, the last day of the month in the arXiv ID is used: it
is never earlier than the real submission, so it cannot leak a paper into an earlier window.

Known limitation (D-118): a paper's latest PDF may contain text added after as_of.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

RESOLVER_VERSION = "dates-2"  # dates-1 + January 1 placeholders (D-133)
EARLIEST_PLAUSIBLE = date(1990, 1, 1)
_NEW_ID = re.compile(r"^(\d{2})(\d{2})\.\d{4,5}(v\d+)?$")
_OLD_ID = re.compile(r"^[a-z\-]+(\.[A-Z]{2})?/(\d{2})(\d{2})\d{3}(v\d+)?$")
# Lower number wins among equal dates, so the provenance stays stable.
SOURCE_PRIORITY = {"arxiv.v1": 0, "openalex.publication_date": 1,
                   "semantic_scholar.publicationDate": 2, "crossref.issued": 3,
                   "record.first_version_date": 4, "record.published_date": 5,
                   "arxiv.id_month_end": 6}


@dataclass(frozen=True)
class DateCandidate:
    source: str
    value: date
    suspect: bool = False


@dataclass(frozen=True)
class AvailableDate:
    value: date | None
    source: str | None
    date_suspect: bool
    candidates: tuple[DateCandidate, ...] = field(default_factory=tuple)

    def candidates_json(self) -> list[dict[str, Any]]:
        return [{"source": c.source, "date": c.value.isoformat(), "suspect": c.suspect}
                for c in self.candidates]


def _key(c: DateCandidate) -> tuple[date, int]:
    return c.value, SOURCE_PRIORITY.get(c.source, 99)


def _placeholder(c: DateCandidate, candidates: Sequence[DateCandidate]) -> bool:
    """A January 1 date is a year-only placeholder when another candidate has a later date in
    the same year (OpenAlex reports 2023-01-01 for QLoRA, whose arXiv v1 is 2023-05-23)."""
    return (c.value.month == 1 and c.value.day == 1
            and any(o.value.year == c.value.year and o.value > c.value for o in candidates))


def resolve_available_date(candidates: Sequence[DateCandidate], *,
                           today: date) -> AvailableDate:
    marked = tuple(DateCandidate(c.source, c.value, c.suspect or not (
        EARLIEST_PLAUSIBLE <= c.value <= today) or _placeholder(c, candidates))
        for c in candidates)
    trusted = [c for c in marked if not c.suspect]
    if trusted:
        best = min(trusted, key=_key)
        return AvailableDate(best.value, best.source, False, marked)
    usable = [c for c in marked if c.value <= today]
    if usable:
        best = min(usable, key=_key)
        return AvailableDate(best.value, best.source, True, marked)
    return AvailableDate(None, None, bool(marked), marked)


def arxiv_month_end(arxiv_id: str | None) -> date | None:
    """Last day of the submission month encoded in an arXiv ID (an upper bound on v1)."""
    if not arxiv_id:
        return None
    new = _NEW_ID.match(arxiv_id)
    old = _OLD_ID.match(arxiv_id)
    if new:
        yy, mm = int(new.group(1)), int(new.group(2))
    elif old:
        yy, mm = int(old.group(2)), int(old.group(3))
    else:
        return None
    if not 1 <= mm <= 12:
        return None
    year = 2000 + yy if yy < 91 else 1900 + yy
    return date(year, mm, calendar.monthrange(year, mm)[1])


def _parse(value: Any) -> date | None:
    if not isinstance(value, str) or len(value) < 10:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def candidates_from_raw(raw: Iterable[dict[str, Any]], *, suspect: bool) -> list[DateCandidate]:
    """Publication dates from stored provider records (paper_metadata.raw)."""
    out: list[DateCandidate] = []
    for entry in raw:
        record = entry.get("record") or {}
        provider = entry.get("provider")
        if provider == "openalex":
            value = _parse(record.get("publication_date"))
            if value:
                out.append(DateCandidate("openalex.publication_date", value, suspect))
        elif provider == "semantic_scholar":
            value = _parse(record.get("publicationDate"))
            if value:
                out.append(DateCandidate("semantic_scholar.publicationDate", value, suspect))
    return list(dict.fromkeys(out))
