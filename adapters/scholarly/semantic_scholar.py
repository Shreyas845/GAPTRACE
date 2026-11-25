"""Semantic Scholar Graph API client (B4, B5). Uses a key header only when configured."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any

from adapters.http_client import CachedHttp
from adapters.scholarly import CitationRecord, ScholarlyPaper
from adapters.scholarly.ids import ARXIV_DOI_PREFIX, normalize_doi

BASE_URL = "https://api.semanticscholar.org/graph/v1"
PAPER_FIELDS = ("paperId,externalIds,title,year,publicationDate,venue,authors,citationCount,"
                "isOpenAccess,openAccessPdf,abstract,publicationTypes")
CITATION_FIELDS = ("contexts,intents,isInfluential,paperId,externalIds,title,year,"
                   "publicationDate,venue,authors")
SEARCH_PAGE_MAX = 100
CITATION_PAGE_MAX = 1000
BATCH_MAX = 500
EARLIEST_PLAUSIBLE_YEAR = 1900


def assess_citing_date(publication_date: str | None, year: int | None, cited_date: date | None,
                       today: date, *, exact_source: str = "semantic_scholar.publicationDate",
                       year_source: str = "semantic_scholar.year",
                       ) -> tuple[date | None, str | None, bool, str | None]:
    """Date, date source, date_suspect and a note for a citing paper (B5).

    A year-only date becomes 31 December, the latest possible day, so an imprecise date
    can never place a paper inside an earlier as-of window.
    """
    if publication_date:
        when, source = date.fromisoformat(publication_date), exact_source
    elif year:
        when, source = date(year, 12, 31), year_source
    else:
        return None, None, True, "no date"
    if when > today:
        return today, source, True, f"future date {when} capped to {today}"
    if when.year < EARLIEST_PLAUSIBLE_YEAR:
        return when, source, True, "implausibly early date"
    if cited_date is not None and when < cited_date:
        return when, source, True, f"dated before the cited paper ({cited_date})"
    return when, source, False, None


def parse_paper(raw: dict[str, Any]) -> ScholarlyPaper:
    ext = raw.get("externalIds") or {}
    doi = normalize_doi(ext.get("DOI"))
    arxiv = ext.get("ArXiv")
    published = raw.get("publicationDate")
    preprint = bool(arxiv) and (doi is None or doi.startswith(ARXIV_DOI_PREFIX))
    return ScholarlyPaper(
        source_key=f"semantic_scholar:{raw.get('paperId')}", provider="semantic_scholar",
        provider_ids={k: v for k, v in {"s2": raw.get("paperId"), "doi": doi,
                                         "arxiv": arxiv}.items() if v},
        doi=doi, arxiv_id=arxiv, s2_id=raw.get("paperId"), title=raw.get("title") or "",
        authors=[a["name"] for a in raw.get("authors") or [] if a.get("name")],
        venue=raw.get("venue") or None, year=raw.get("year"),
        published_date=date.fromisoformat(published) if published else None,
        date_source="semantic_scholar.publicationDate" if published else None,
        abstract=raw.get("abstract"),
        citation_counts=({"semantic_scholar": int(raw["citationCount"])}
                         if raw.get("citationCount") is not None else {}),
        publication_status="preprint" if preprint else ("published" if doi else None),
        raw=raw)


class SemanticScholarClient:
    name = "semantic_scholar"

    def __init__(self, http: CachedHttp, *, base_url: str = BASE_URL, api_key: str = "",
                 page_size: int = CITATION_PAGE_MAX) -> None:
        self.http = http
        self.base_url = base_url.rstrip("/")
        self.headers = {"x-api-key": api_key} if api_key else {}
        self.page_size = min(page_size, CITATION_PAGE_MAX)

    def search(self, query: str, *, year: int | None = None,
               limit: int = 20) -> list[ScholarlyPaper]:
        papers: list[ScholarlyPaper] = []
        offset: int | None = 0
        while offset is not None and len(papers) < limit:
            params: dict[str, Any] = {"query": query, "fields": PAPER_FIELDS, "offset": offset,
                                      "limit": min(SEARCH_PAGE_MAX, limit - len(papers))}
            if year is not None:
                params["year"] = str(year)
            body = self.http.get_json(f"{self.base_url}/paper/search", params=params,
                                      headers=self.headers).data
            data = body.get("data") or []
            papers += [parse_paper(p) for p in data]
            offset = body.get("next") if data else None
        return papers[:limit]

    def batch(self, refs: Sequence[str]) -> list[ScholarlyPaper | None]:
        out: list[ScholarlyPaper | None] = []
        for start in range(0, len(refs), BATCH_MAX):
            chunk = list(refs[start:start + BATCH_MAX])
            body = self.http.post_json(f"{self.base_url}/paper/batch", {"ids": chunk},
                                       params={"fields": PAPER_FIELDS}, headers=self.headers).data
            out += [parse_paper(p) if p else None for p in body]
        return out

    def citations(self, ref: str, *, limit: int, cited_date: date | None,
                  today: date) -> list[CitationRecord]:
        """Citing papers, newest first from the API, re-sorted contexts first (B5)."""
        records: list[CitationRecord] = []
        offset: int | None = 0
        while offset is not None and len(records) < limit:
            params = {"fields": CITATION_FIELDS, "offset": offset,
                      "limit": min(self.page_size, limit - len(records))}
            body = self.http.get_json(f"{self.base_url}/paper/{ref}/citations", params=params,
                                      headers=self.headers).data
            data = body.get("data") or []
            for item in data:
                raw = item.get("citingPaper") or {}
                if not raw.get("paperId"):
                    continue
                paper = parse_paper(raw)
                when, source, suspect, note = assess_citing_date(
                    raw.get("publicationDate"), raw.get("year"), cited_date, today)
                paper = paper.model_copy(update={"published_date": when, "date_source": source})
                records.append(CitationRecord(
                    citing=paper, contexts=[c for c in item.get("contexts") or [] if c],
                    intents=item.get("intents") or [],
                    is_influential=bool(item.get("isInfluential")), date_source=source,
                    date_suspect=suspect, date_note=note))
            offset = body.get("next") if data else None
        records = records[:limit]
        records.sort(key=lambda r: (not r.contexts, r.date_suspect,
                                    -(r.citing.published_date or date.min).toordinal()))
        return records
