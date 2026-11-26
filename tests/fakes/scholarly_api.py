"""An offline stand-in for OpenAlex, Semantic Scholar, Crossref and PDF hosts, serving the
synthetic fixtures in tests/fixtures/api through httpx.MockTransport (no sockets)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

API = Path(__file__).resolve().parents[1] / "fixtures" / "api"

W1_REFS = {"s2-w1", "DOI:10.48550/arxiv.2005.00001", "ARXIV:2005.00001"}


def _load(name: str) -> Any:
    return json.loads((API / name).read_text(encoding="utf-8"))


def _norm_doi(doi: str) -> str:
    return doi.lower().removeprefix("https://doi.org/")


class FakeScholarlyApi:
    def __init__(self, pdfs: dict[str, bytes] | None = None,
                 openalex_works: list[dict[str, Any]] | None = None,
                 s2_rate_limited: bool = False,
                 citers_of: dict[str, list[dict[str, Any]]] | None = None,
                 arxiv_feed: str | None = None, match_search: bool = False) -> None:
        self.openalex = openalex_works or _load("openalex_works.json")["results"]
        self.openalex_citers = _load("openalex_citers_w1.json")["results"]
        self.s2_rate_limited = s2_rate_limited
        self.s2_search = _load("s2_search.json")["data"]
        self.s2_citations = _load("s2_citations_w1.json")["data"]
        self.crossref = {k: v for k, v in _load("crossref_works.json").items()
                         if not k.startswith("_")}
        self.pdfs = dict(pdfs or {})
        self.citers_of: dict[str, list[dict[str, Any]]] = dict(citers_of or {})
        self.arxiv_feed = arxiv_feed
        self.match_search = match_search  # opt-in: keyword search filters titles
        self.requests: list[httpx.Request] = []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=self.transport(), follow_redirects=True)

    def hits(self, host: str) -> int:
        return sum(1 for r in self.requests if r.url.host == host)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url, host, path = str(request.url), request.url.host, request.url.path
        if host == "api.openalex.org":
            return self._openalex(request, path)
        if host == "export.arxiv.org":
            if self.arxiv_feed is None:
                return httpx.Response(503, text="no arXiv fixture")
            return httpx.Response(200, text=self.arxiv_feed)
        if host == "api.semanticscholar.org":
            return self._s2(request, path)
        if host == "api.crossref.org":
            doi = _norm_doi(path.removeprefix("/works/"))
            if doi in self.crossref:
                return httpx.Response(200, json=self.crossref[doi])
            return httpx.Response(404, json={"status": "error"})
        if url in self.pdfs:
            return httpx.Response(200, content=self.pdfs[url],
                                  headers={"Content-Type": "application/pdf"})
        if url.endswith(".pdf") or "/pdf/" in url:
            return httpx.Response(200, content=b"<html>login wall</html>",
                                  headers={"Content-Type": "text/html"})
        return httpx.Response(404)

    def _openalex(self, request: httpx.Request, path: str) -> httpx.Response:
        if path.startswith("/works/doi:"):
            doi = _norm_doi(path.removeprefix("/works/doi:"))
            for work in self.openalex:
                if work["doi"] and _norm_doi(work["doi"]) == doi:
                    return httpx.Response(200, json=work)
            return httpx.Response(404, json={"error": "not found"})
        filters = dict(f.split(":", 1) for f in request.url.params.get("filter", "").split(",")
                       if ":" in f)
        if path == "/works" and "cites" in filters:
            works = []
            for cited in filters["cites"].split("|"):
                works += [w for w in self.citers_of.get(cited, self.openalex_citers
                                                        if cited == "W9000000001" else [])
                          if w not in works]
            works = self._window(works, filters)
            if request.url.params.get("sort") == "publication_date:asc":
                works.sort(key=lambda w: w.get("publication_date") or "")
            per_page = int(request.url.params.get("per-page", "25"))
            return httpx.Response(200, json={"meta": {"count": len(works), "next_cursor": None},
                                             "results": works[:per_page]})
        if path == "/works":
            works = self._window(self.openalex, filters)
            if "publication_year" in filters:
                year = int(filters["publication_year"])
                works = [w for w in works if w["publication_year"] == year]
            if self.match_search and (query := request.url.params.get("search")):
                words = {w.lower() for w in query.split()}
                works = [w for w in works if words & set((w.get("title") or "").lower()
                                                         .replace("-", " ").split())]
            per_page = int(request.url.params.get("per-page", "25"))
            return httpx.Response(200, json={"meta": {"count": len(works), "next_cursor": None,
                                                      "per_page": per_page},
                                             "results": works[:per_page]})
        return httpx.Response(404)

    @staticmethod
    def _window(works: list[dict[str, Any]], filters: dict[str, str]) -> list[dict[str, Any]]:
        start, end = filters.get("from_publication_date"), filters.get("to_publication_date")
        return [w for w in works
                if (start is None or (w.get("publication_date") or "") >= start)
                and (end is None or (w.get("publication_date") or "9999") <= end)]

    def _s2(self, request: httpx.Request, path: str) -> httpx.Response:
        if self.s2_rate_limited:
            return httpx.Response(429, json={"message": "Too Many Requests"})
        if path == "/graph/v1/paper/search":
            year = request.url.params.get("year")
            papers = [p for p in self.s2_search if year is None or str(p["year"]) == year]
            offset = int(request.url.params.get("offset", "0"))
            limit = int(request.url.params.get("limit", "10"))
            page = papers[offset:offset + limit]
            body: dict[str, Any] = {"total": len(papers), "offset": offset, "data": page}
            if offset + limit < len(papers):
                body["next"] = offset + limit
            return httpx.Response(200, json=body)
        if path == "/graph/v1/paper/batch":
            ids = json.loads(request.content)["ids"]
            return httpx.Response(200, json=[self._s2_lookup(i) for i in ids])
        if path.startswith("/graph/v1/paper/") and path.endswith("/citations"):
            ref = path.removeprefix("/graph/v1/paper/").removesuffix("/citations")
            data = self.s2_citations if ref in W1_REFS or ref.lower() in {
                r.lower() for r in W1_REFS} else []
            offset = int(request.url.params.get("offset", "0"))
            limit = int(request.url.params.get("limit", "100"))
            page = data[offset:offset + limit]
            body = {"offset": offset, "data": page}
            if offset + limit < len(data):
                body["next"] = offset + limit
            return httpx.Response(200, json=body)
        return httpx.Response(404)

    def _s2_lookup(self, ref: str) -> dict[str, Any] | None:
        kind, _, value = ref.partition(":")
        for paper in self.s2_search:
            ext = paper["externalIds"]
            if kind == "DOI" and ext.get("DOI", "").lower() == value.lower():
                return paper
            if kind == "ARXIV" and ext.get("ArXiv") == value:
                return paper
        return None
