"""OpenAlex client (B4): contact email in the polite pool when configured, a key only when
configured, cursor pagination, raw records kept on each paper."""

from __future__ import annotations

from datetime import date
from typing import Any

from adapters.http_client import CachedHttp, HttpError
from adapters.scholarly import VERSION_TYPES, OALocation, ScholarlyPaper
from adapters.scholarly.ids import arxiv_doi, extract_arxiv_id, normalize_doi

BASE_URL = "https://api.openalex.org"
SELECT = ("id,doi,title,display_name,publication_year,publication_date,type,ids,authorships,"
          "primary_location,locations,best_oa_location,open_access,is_retracted,cited_by_count,"
          "abstract_inverted_index")
MAX_PER_PAGE = 200


def _short_id(value: str | None) -> str | None:
    return value.rsplit("/", 1)[-1] if value else None


def _abstract(index: dict[str, list[int]] | None) -> str | None:
    if not index:
        return None
    positions = sorted((pos, word) for word, poss in index.items() for pos in poss)
    return " ".join(word for _, word in positions)


def _location(raw: dict[str, Any] | None) -> OALocation | None:
    if not raw:
        return None
    source = raw.get("source") or {}
    return OALocation(landing_url=raw.get("landing_page_url"), pdf_url=raw.get("pdf_url"),
                      license=raw.get("license"),
                      version_type=VERSION_TYPES.get(raw.get("version") or ""),
                      source_name=source.get("display_name"), source_type=source.get("type"))


def parse_work(work: dict[str, Any]) -> ScholarlyPaper:
    doi = normalize_doi(work.get("doi"))
    locations = [work.get("best_oa_location"), *(work.get("locations") or [])]
    arxiv = extract_arxiv_id(doi) if doi and doi.startswith("10.48550/") else None
    for loc in locations:
        if loc and not arxiv:
            arxiv = (extract_arxiv_id(loc.get("landing_page_url"))
                     or extract_arxiv_id(loc.get("pdf_url")))
    oa: list[OALocation] = []
    seen: set[tuple[str | None, str | None]] = set()
    for loc in locations:
        parsed = _location(loc) if loc and loc.get("is_oa") else None
        if parsed and (parsed.landing_url, parsed.pdf_url) not in seen:
            seen.add((parsed.landing_url, parsed.pdf_url))
            oa.append(parsed)
    primary = work.get("primary_location") or {}
    source_type = (primary.get("source") or {}).get("type")
    preprint = work.get("type") == "preprint" or (
        source_type == "repository" and primary.get("version") == "submittedVersion")
    published = work.get("publication_date")
    openalex_id = _short_id(work.get("id"))
    best = oa[0] if oa else None
    return ScholarlyPaper(
        source_key=f"openalex:{openalex_id}", provider="openalex",
        provider_ids={k: v for k, v in {"openalex": openalex_id, "doi": doi,
                                         "arxiv": arxiv}.items() if v},
        doi=doi, arxiv_id=arxiv, openalex_id=openalex_id,
        title=work.get("title") or work.get("display_name") or "",
        authors=[a["author"]["display_name"] for a in work.get("authorships") or []
                 if (a.get("author") or {}).get("display_name")],
        venue=(primary.get("source") or {}).get("display_name"),
        year=work.get("publication_year"),
        published_date=date.fromisoformat(published) if published else None,
        date_source="openalex.publication_date" if published else None,
        oa_pdf_url=best.pdf_url if best else None, oa_locations=oa,
        abstract=_abstract(work.get("abstract_inverted_index")),
        is_retracted=work.get("is_retracted"),
        citation_counts={"openalex": int(work.get("cited_by_count") or 0)},
        publication_status="preprint" if preprint else "published",
        work_type=work.get("type"), raw=work)


def _window(start: date, end: date) -> str:
    return f"from_publication_date:{start.isoformat()},to_publication_date:{end.isoformat()}"


class OpenAlexClient:
    name = "openalex"

    def __init__(self, http: CachedHttp, *, base_url: str = BASE_URL, contact_email: str = "",
                 api_key: str = "") -> None:
        self.http = http
        self.base_url = base_url.rstrip("/")
        self.contact_email = contact_email
        self.api_key = api_key
        self.truncated_queries = 0

    def _params(self, extra: dict[str, Any]) -> dict[str, Any]:
        params = dict(extra)
        if self.contact_email:
            params["mailto"] = self.contact_email
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def _pages(self, base: dict[str, Any], limit: int) -> list[ScholarlyPaper]:
        """Cursor paging with an API key. Without one OpenAlex refuses cursor pages after the
        first (HTTP 401), so a single page of at most 200 is fetched and any shortfall is
        counted in `truncated_queries` (D-100)."""
        papers: list[ScholarlyPaper] = []
        if not self.api_key:
            params = {**base, "per-page": min(MAX_PER_PAGE, limit)}
            body = self.http.get_json(f"{self.base_url}/works", params=self._params(params),
                                      secret_params=("api_key",)).data
            papers = [parse_work(w) for w in body.get("results") or []]
            total = int((body.get("meta") or {}).get("count") or len(papers))
            if limit > len(papers) and total > len(papers):
                self.truncated_queries += 1
            return papers[:limit]
        cursor: str | None = "*"
        while cursor and len(papers) < limit:
            params = {**base, "per-page": min(MAX_PER_PAGE, limit - len(papers)),
                      "cursor": cursor}
            body = self.http.get_json(f"{self.base_url}/works", params=self._params(params),
                                      secret_params=("api_key",)).data
            results = body.get("results") or []
            papers += [parse_work(w) for w in results]
            cursor = (body.get("meta") or {}).get("next_cursor") if results else None
        return papers[:limit]

    def search(self, query: str, *, year: int | None = None,
               limit: int = 25) -> list[ScholarlyPaper]:
        base: dict[str, Any] = {"search": query, "select": SELECT}
        if year is not None:
            base["filter"] = f"publication_year:{year}"
        return self._pages(base, limit)

    def citing_works(self, openalex_id: str, *, limit: int) -> list[ScholarlyPaper]:
        """Works that cite `openalex_id` (filter cites:), most-cited first. OpenAlex has no
        citation contexts."""
        return self._pages({"filter": f"cites:{openalex_id}", "sort": "cited_by_count:desc",
                            "select": SELECT}, limit)

    def citing_in_window(self, openalex_id: str, *, start: date, end: date,
                         limit: int) -> list[ScholarlyPaper]:
        """Citers published in [start, end], oldest first (Addendum 4 D6a: never newest-first,
        so the earliest closing candidates are not cut off by the limit)."""
        return self._pages({"filter": f"cites:{openalex_id},{_window(start, end)}",
                            "sort": "publication_date:asc", "select": SELECT}, limit)

    def citing_search_in_window(self, cites: str, query: str, *, start: date, end: date,
                                limit: int) -> list[ScholarlyPaper]:
        """Citers of `cites` (one ID or several joined by "|") in [start, end] that match
        `query`, most relevant first (D-138)."""
        return self._pages({"filter": f"cites:{cites},{_window(start, end)}",
                            "search": query, "select": SELECT}, limit)

    def works_by_title(self, title: str, *, limit: int = 10) -> list[ScholarlyPaper]:
        """Works whose title matches `title` (OpenAlex splits preprint and venue records)."""
        clean = " ".join("".join(c if c.isalnum() else " " for c in title).split())
        if not clean:
            return []
        return self._pages({"filter": f"title.search:{clean}", "select": SELECT}, limit)

    def search_in_window(self, query: str, *, start: date, end: date,
                         limit: int) -> list[ScholarlyPaper]:
        """Keyword search restricted to publication dates in [start, end] (D6b)."""
        return self._pages({"search": query, "filter": _window(start, end), "select": SELECT},
                           limit)

    def work_by_doi(self, doi: str) -> ScholarlyPaper | None:
        normalized = normalize_doi(doi)
        if not normalized:
            return None
        try:
            body = self.http.get_json(f"{self.base_url}/works/doi:{normalized}",
                                      params=self._params({"select": SELECT}),
                                      secret_params=("api_key",)).data
        except HttpError as exc:
            if exc.status == 404:
                return None
            raise
        return parse_work(body)

    def work_by_arxiv(self, arxiv_id: str) -> ScholarlyPaper | None:
        return self.work_by_doi(arxiv_doi(arxiv_id))
