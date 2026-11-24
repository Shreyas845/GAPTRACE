"""Crossref client (B4, B8): retraction status, license and dates for DOIs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from adapters.http_client import CachedHttp, HttpError
from adapters.scholarly.ids import normalize_doi

BASE_URL = "https://api.crossref.org"
RETRACTION_TYPES = {"retraction", "removal", "withdrawal"}


@dataclass(frozen=True)
class CrossrefWork:
    doi: str
    is_retracted: bool
    license_url: str | None
    published_date: date | None
    work_type: str | None
    citation_count: int | None
    raw: dict[str, Any]


def _date(parts: dict[str, Any] | None) -> date | None:
    values = ((parts or {}).get("date-parts") or [[None]])[0]
    if not values or values[0] is None:
        return None
    year, month, day = (list(values) + [1, 1])[:3]
    return date(int(year), int(month or 1), int(day or 1))


class CrossrefClient:
    name = "crossref"

    def __init__(self, http: CachedHttp, *, base_url: str = BASE_URL,
                 contact_email: str = "") -> None:
        self.http = http
        self.base_url = base_url.rstrip("/")
        self.contact_email = contact_email

    def search_titles(self, query: str, rows: int = 1) -> list[str]:
        params: dict[str, Any] = {"query": query, "rows": rows, "select": "DOI,title"}
        if self.contact_email:
            params["mailto"] = self.contact_email
        body = self.http.get_json(f"{self.base_url}/works", params=params).data
        items = (body.get("message") or {}).get("items") or []
        return [(item.get("title") or ["(no title)"])[0] for item in items]

    def work(self, doi: str) -> CrossrefWork | None:
        normalized = normalize_doi(doi)
        if not normalized:
            return None
        params = {"mailto": self.contact_email} if self.contact_email else {}
        try:
            body = self.http.get_json(f"{self.base_url}/works/{normalized}", params=params).data
        except HttpError as exc:
            if exc.status == 404:
                return None
            raise
        message = body.get("message") or {}
        updates = message.get("updated-by") or []
        licenses = message.get("license") or []
        count = message.get("is-referenced-by-count")
        return CrossrefWork(
            doi=normalized,
            is_retracted=any((u.get("type") or "").lower() in RETRACTION_TYPES for u in updates),
            license_url=licenses[0].get("URL") if licenses else None,
            published_date=_date(message.get("published") or message.get("issued")),
            work_type=message.get("type"),
            citation_count=int(count) if count is not None else None, raw=message)
