"""arXiv export API client (Atom XML): v1 submission dates (Addendum 4 D2) and keyword
search restricted to a submission-date window (D6b). At most one request per 3 seconds
(Addendum 2 B3), enforced by the shared HTTP client's per-host interval."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from datetime import date, datetime

from adapters.http_client import CachedHttp
from adapters.scholarly import OALocation, ScholarlyPaper

BASE_URL = "https://export.arxiv.org/api/query"
MAX_IDS_PER_REQUEST = 50
MAX_RESULTS = 100
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_ID = re.compile(r"arxiv\.org/abs/(?P<id>[^v\s]+?)(?:v(?P<v>\d+))?$")
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]{2,}")
QUERY_STOPWORDS = frozenset(
    "the and for with from that this these those into than then over under using use "
    "used via are was were been being has have had its their our not any all can may "
    "such each per more most also only both other new study paper result results show "
    "shows report reports published method methods model models approach evaluate "
    "evaluated evaluation".split())


def _text(node: ET.Element | None) -> str:
    return " ".join((node.text or "").split()) if node is not None else ""


def _date(value: str) -> date | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def parse_feed(xml_text: str) -> list[ScholarlyPaper]:
    """Entries of an arXiv Atom feed. `published` is the v1 submission date."""
    root = ET.fromstring(xml_text)  # noqa: S314 - arXiv's own API; no DTDs are expanded
    out = []
    for entry in root.findall("a:entry", NS):
        match = _ID.search(_text(entry.find("a:id", NS)))
        if match is None:
            continue
        arxiv_id = match.group("id")
        published = _date(_text(entry.find("a:published", NS)))
        pdf = next((link.get("href") for link in entry.findall("a:link", NS)
                    if link.get("title") == "pdf"), None)
        landing = f"https://arxiv.org/abs/{arxiv_id}"
        doi = _text(entry.find("arxiv:doi", NS)) or None
        out.append(ScholarlyPaper(
            source_key=f"arxiv:{arxiv_id}", provider="arxiv",
            provider_ids={"arxiv": arxiv_id, **({"doi": doi} if doi else {})},
            doi=doi, arxiv_id=arxiv_id, title=_text(entry.find("a:title", NS)),
            authors=[_text(a.find("a:name", NS)) for a in entry.findall("a:author", NS)],
            year=published.year if published else None,
            first_version_date=published, published_date=None,
            date_source="arxiv.v1" if published else None,
            oa_pdf_url=pdf,
            oa_locations=[OALocation(landing_url=landing, pdf_url=pdf, version_type="preprint",
                                     source_name="arXiv", source_type="repository")],
            abstract=_text(entry.find("a:summary", NS)) or None,
            publication_status="preprint"))
    return out


def keyword_query(text: str, max_terms: int = 6) -> str:
    """An arXiv `all:` AND-query from the most specific words of a condition."""
    words = []
    for w in _WORD.findall(text):
        lw = w.lower()
        if lw not in QUERY_STOPWORDS and lw not in words:
            words.append(lw)
    return " AND ".join(f"all:{w}" for w in words[:max_terms])


class ArxivClient:
    name = "arxiv"

    def __init__(self, http: CachedHttp, *, base_url: str = BASE_URL) -> None:
        self.http = http
        self.base_url = base_url

    def by_ids(self, arxiv_ids: Sequence[str]) -> dict[str, ScholarlyPaper]:
        """Entries for the given arXiv IDs (without version suffix), keyed by ID."""
        ids = list(dict.fromkeys(i for i in arxiv_ids if i))
        out: dict[str, ScholarlyPaper] = {}
        for start in range(0, len(ids), MAX_IDS_PER_REQUEST):
            batch = ids[start:start + MAX_IDS_PER_REQUEST]
            body = self.http.get_text(self.base_url, params={
                "id_list": ",".join(batch), "max_results": len(batch)}).text
            out.update({p.arxiv_id: p for p in parse_feed(body) if p.arxiv_id})
        return out

    def search(self, query: str, *, start: date, end: date, limit: int = 25,
               categories: Sequence[str] = ()) -> list[ScholarlyPaper]:
        """Papers whose v1 submission date is in [start, end], most relevant first; with
        `categories`, only papers listed in one of those arXiv categories."""
        if not query:
            return []
        window = f"submittedDate:[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]"
        cats = (" AND (" + " OR ".join(f"cat:{c}" for c in categories) + ")"
                if categories else "")
        body = self.http.get_text(self.base_url, params={
            "search_query": f"({query}){cats} AND {window}", "start": 0,
            "max_results": min(limit, MAX_RESULTS), "sortBy": "relevance"}).text
        return [p for p in parse_feed(body)
                if p.first_version_date and start <= p.first_version_date <= end]
