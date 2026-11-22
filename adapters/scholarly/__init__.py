"""Scholarly API interface. Real OpenAlex, Semantic Scholar and Crossref clients arrive in
Phase 2; only the interface and a fixture-backed mock exist now."""

from datetime import date
from typing import Protocol

from pydantic import BaseModel, Field


class ScholarlySection(BaseModel):
    name: str
    text: str


class ScholarlyPaper(BaseModel):
    """Metadata as a source returns it; E2 turns it into a PaperRecord with provenance."""

    source_key: str
    doi: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None
    s2_id: str | None = None
    title: str
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    published_date: date | None = None
    first_version_date: date | None = None
    date_source: str | None = None
    oa_pdf_url: str | None = None
    domain: str | None = None
    cites: list[str] = Field(default_factory=list)
    role_hint: str | None = None  # fixture-only; real sources leave it None


class ScholarlySource(Protocol):
    name: str
    is_mock: bool

    def search(self, query: str, *, until: date, limit: int, domain: str | None = None,
               min_overlap: float = 0.0) -> list[ScholarlyPaper]: ...

    def citing_papers(self, source_key: str, *, until: date,
                      limit: int) -> list[ScholarlyPaper]: ...

    def fetch_full_text(self, paper: ScholarlyPaper) -> list[ScholarlySection] | None: ...


__all__ = ["ScholarlyPaper", "ScholarlySection", "ScholarlySource"]
