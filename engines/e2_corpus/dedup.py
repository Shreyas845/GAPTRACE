"""Deduplication and version linking (docs/PLAN_ADDENDUM_2.md B8, DECISIONS D-070).

Order: normalized DOI, then provider IDs, then title matches. A title match (exact or
RapidFuzz) only counts when authors overlap and years are within one; a title score alone
never merges. Records whose identifiers conflict, or whose publication status differs
(preprint vs published), are linked through version_links instead of merged.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date

from rapidfuzz import fuzz

from adapters.scholarly import OALocation, ScholarlyPaper
from adapters.scholarly.ids import (
    ARXIV_DOI_PREFIX,
    arxiv_doi,
    author_key,
    extract_arxiv_id,
    normalize_doi,
    normalize_title,
)
from contracts.ids import paper_id as make_paper_id

FUZZY_TITLE_THRESHOLD = 93.0
MAX_YEAR_GAP = 1
PROVIDER_PREFERENCE = ("openalex", "semantic_scholar", "crossref", "fixture")


@dataclass
class CanonicalPaper:
    records: list[ScholarlyPaper]
    doi: str | None
    arxiv_id: str | None
    openalex_id: str | None
    s2_id: str | None
    title: str
    authors: list[str]
    venue: str | None
    year: int | None
    published_date: date | None
    first_version_date: date | None
    date_source: str | None
    oa_locations: list[OALocation]
    abstract: str | None
    is_retracted: bool
    retraction_sources: list[str]
    citation_counts: dict[str, int]
    publication_status: str | None
    version_links: list[str] = field(default_factory=list)

    @property
    def paper_id(self) -> str:
        """arXiv-only papers are keyed by their arXiv DOI whichever provider found them."""
        doi = self.doi or (arxiv_doi(self.arxiv_id) if self.arxiv_id else None)
        return make_paper_id(doi=doi, arxiv_id=self.arxiv_id, title=self.title, year=self.year)

    @property
    def provider_ids(self) -> dict[str, str]:
        ids = {"doi": self.doi, "arxiv": self.arxiv_id, "openalex": self.openalex_id,
               "s2": self.s2_id}
        return {k: v for k, v in ids.items() if v}

    @property
    def link(self) -> str:
        if self.doi and not self.doi.startswith(ARXIV_DOI_PREFIX):
            return f"https://doi.org/{self.doi}"
        if self.arxiv_id:
            return f"https://arxiv.org/abs/{self.arxiv_id}"
        if self.doi:
            return f"https://doi.org/{self.doi}"
        return f"paper:{self.paper_id}"


def has_paper_id(c: CanonicalPaper) -> bool:
    """Whether contracts.ids.paper_id can key this merged record: a DOI, an arXiv ID, or a
    title and a year. Some provider search results have none of them."""
    return bool(c.doi or c.arxiv_id or (c.title and c.year is not None))


def _ids(p: ScholarlyPaper) -> tuple[str | None, str | None]:
    """(non-arXiv DOI, arXiv id) for conflict checks."""
    doi = normalize_doi(p.doi)
    arxiv = p.arxiv_id or (extract_arxiv_id(doi) if doi and doi.startswith(ARXIV_DOI_PREFIX)
                           else None)
    return (doi if doi and not doi.startswith(ARXIV_DOI_PREFIX) else None), arxiv


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _authors_overlap(a: ScholarlyPaper, b: ScholarlyPaper) -> bool:
    keys_a = {author_key(n) for n in a.authors} - {""}
    keys_b = {author_key(n) for n in b.authors} - {""}
    return bool(keys_a & keys_b)


def _years_close(a: ScholarlyPaper, b: ScholarlyPaper) -> bool:
    return a.year is not None and b.year is not None and abs(a.year - b.year) <= MAX_YEAR_GAP


def _group_ids(members: Sequence[ScholarlyPaper]) -> tuple[set[str], set[str], set[str]]:
    dois = {d for d, _ in map(_ids, members) if d}
    arxivs = {a for _, a in map(_ids, members) if a}
    statuses = {m.publication_status for m in members if m.publication_status}
    return dois, arxivs, statuses


def _same_version(group_a: Sequence[ScholarlyPaper], group_b: Sequence[ScholarlyPaper]) -> bool:
    dois_a, arxiv_a, status_a = _group_ids(group_a)
    dois_b, arxiv_b, status_b = _group_ids(group_b)
    if dois_a and dois_b and not dois_a & dois_b:
        return False
    if arxiv_a and arxiv_b and not arxiv_a & arxiv_b:
        return False
    return not (status_a and status_b and not status_a & status_b)


def _first[T](ranked: Sequence[ScholarlyPaper],
              get: Callable[[ScholarlyPaper], T | None]) -> T | None:
    return next((value for p in ranked if (value := get(p))), None)


def _canonical(members: list[ScholarlyPaper]) -> CanonicalPaper:
    ranked = sorted(members, key=lambda p: (
        PROVIDER_PREFERENCE.index(p.provider) if p.provider in PROVIDER_PREFERENCE else 99,
        p.source_key))
    best = ranked[0]
    dois = [normalize_doi(p.doi) for p in ranked if p.doi]
    doi = next((d for d in dois if d and not d.startswith(ARXIV_DOI_PREFIX)), None) or \
        (dois[0] if dois else None)
    arxiv = next((a for _, a in map(_ids, ranked) if a), None)
    dates = [p.published_date for p in ranked if p.published_date]
    dates += [p.first_version_date for p in ranked if p.first_version_date]
    counts: dict[str, int] = {}
    for p in ranked:
        for provider, n in p.citation_counts.items():
            counts.setdefault(provider, n)
    oa: list[OALocation] = []
    for p in ranked:
        oa += [loc for loc in p.oa_locations if loc not in oa]
    retracted_by = sorted({p.provider for p in ranked if p.is_retracted})
    return CanonicalPaper(
        records=ranked, doi=doi, arxiv_id=arxiv,
        openalex_id=_first(ranked, lambda p: p.openalex_id),
        s2_id=_first(ranked, lambda p: p.s2_id),
        title=_first(ranked, lambda p: p.title) or "",
        authors=_first(ranked, lambda p: p.authors) or [],
        venue=_first(ranked, lambda p: p.venue),
        year=best.year or _first(ranked, lambda p: p.year),
        published_date=best.published_date or _first(ranked, lambda p: p.published_date),
        first_version_date=min(dates) if dates else None,
        date_source=best.date_source or _first(ranked, lambda p: p.date_source),
        oa_locations=oa, abstract=_first(ranked, lambda p: p.abstract),
        is_retracted=bool(retracted_by), retraction_sources=retracted_by,
        citation_counts=dict(sorted(counts.items())),
        publication_status=best.publication_status or _first(
            ranked, lambda p: p.publication_status))


def dedup(papers: Sequence[ScholarlyPaper]) -> list[CanonicalPaper]:
    items = sorted(papers, key=lambda p: p.source_key)
    uf = _UnionFind(len(items))

    # 1. Normalized DOI, then 2. provider IDs: identical identifiers always merge.
    by_key: dict[tuple[str, str], int] = {}
    for i, p in enumerate(items):
        doi, arxiv = _ids(p)
        keys = [("doi", normalize_doi(p.doi) or ""), ("arxiv", arxiv or ""),
                ("openalex", p.openalex_id or ""), ("s2", p.s2_id or "")]
        for key in keys:
            if not key[1]:
                continue
            if key in by_key:
                uf.union(by_key[key], i)
            else:
                by_key[key] = i

    def members(root: int) -> list[ScholarlyPaper]:
        return [items[j] for j in range(len(items)) if uf.find(j) == root]

    # 3. Title matches (exact, then fuzzy) verified by author and year.
    links: set[tuple[int, int]] = set()
    titles = [normalize_title(p.title) for p in items]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if uf.find(i) == uf.find(j) or not titles[i] or not titles[j]:
                continue
            exact = titles[i] == titles[j]
            if not exact and fuzz.token_sort_ratio(titles[i], titles[j]) < FUZZY_TITLE_THRESHOLD:
                continue
            if not (_authors_overlap(items[i], items[j]) and _years_close(items[i], items[j])):
                continue
            ri, rj = uf.find(i), uf.find(j)
            if _same_version(members(ri), members(rj)):
                uf.union(ri, rj)
            else:
                links.add((i, j))

    roots = sorted({uf.find(i) for i in range(len(items))})
    canon = {root: _canonical(members(root)) for root in roots}
    for i, j in sorted(links):
        a, b = canon[uf.find(i)], canon[uf.find(j)]
        if a is b:
            continue
        if b.link not in a.version_links:
            a.version_links.append(b.link)
        if a.link not in b.version_links:
            b.version_links.append(a.link)
    return [canon[root] for root in roots]
