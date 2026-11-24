"""Scholarly API data model and interfaces. Provider clients live in the sibling modules
(openalex, semantic_scholar, crossref); a fixture-backed mock lives in adapters.mocks."""

from datetime import date
from typing import Any, Protocol

from pydantic import BaseModel, Field

VERSION_TYPES = {
    "submittedVersion": "preprint",
    "acceptedVersion": "accepted_manuscript",
    "publishedVersion": "publisher",
}


class ScholarlySection(BaseModel):
    name: str
    text: str


class OALocation(BaseModel):
    """One open-access location as a provider reports it (B3 provenance fields)."""

    landing_url: str | None = None
    pdf_url: str | None = None
    license: str | None = None
    version_type: str | None = None
    source_name: str | None = None
    source_type: str | None = None


class ScholarlyPaper(BaseModel):
    """Metadata as one provider returns it; E2 turns it into a PaperRecord with provenance."""

    source_key: str
    provider: str = "fixture"
    provider_ids: dict[str, str] = Field(default_factory=dict)
    doi: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None
    s2_id: str | None = None
    title: str
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    year: int | None = None
    published_date: date | None = None
    first_version_date: date | None = None
    date_source: str | None = None
    oa_pdf_url: str | None = None
    oa_locations: list[OALocation] = Field(default_factory=list)
    abstract: str | None = None
    is_retracted: bool | None = None
    citation_counts: dict[str, int] = Field(default_factory=dict)
    publication_status: str | None = None
    work_type: str | None = None
    domain: str | None = None
    cites: list[str] = Field(default_factory=list)
    role_hint: str | None = None  # fixture-only; real sources leave it None
    raw: dict[str, Any] = Field(default_factory=dict, repr=False)


class CitationRecord(BaseModel):
    """One citing paper of a cited paper, with Semantic Scholar contexts (B5, B7)."""

    citing: ScholarlyPaper
    contexts: list[str] = Field(default_factory=list)
    intents: list[str] = Field(default_factory=list)
    is_influential: bool = False
    date_source: str | None = None
    date_suspect: bool = False
    date_note: str | None = None


class ScholarlySource(Protocol):
    """The Phase 1 fixture interface, still served by adapters.mocks.MockScholarlySource."""

    name: str
    is_mock: bool

    def search(self, query: str, *, until: date, limit: int, domain: str | None = None,
               min_overlap: float = 0.0) -> list[ScholarlyPaper]: ...

    def citing_papers(self, source_key: str, *, until: date,
                      limit: int) -> list[ScholarlyPaper]: ...

    def fetch_full_text(self, paper: ScholarlyPaper) -> list[ScholarlySection] | None: ...


__all__ = ["VERSION_TYPES", "CitationRecord", "OALocation", "ScholarlyPaper",
           "ScholarlySection", "ScholarlySource"]
