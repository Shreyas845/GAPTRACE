"""Addendum 3 B1/B2: Semantic Scholar first, OpenAlex fallback, idempotent backfill."""

from datetime import date
from pathlib import Path

import pytest
from pydantic import SecretStr
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from adapters.http_client import CachedHttp
from adapters.mocks import MockEmbedder
from adapters.scholarly.crossref import CrossrefClient
from adapters.scholarly.openalex import OpenAlexClient
from adapters.scholarly.semantic_scholar import SemanticScholarClient
from contracts.ids import paper_id
from core.config import PROFILES, Settings
from core.db.models import CitationEdgeRow
from engines.e2_corpus.build import (
    BuildServices,
    BuildState,
    CitedPaper,
    backfill_citations,
    fetch_citations_for,
)
from tests.fakes.scholarly_api import FakeScholarlyApi

pytestmark = pytest.mark.db

TODAY = date(2026, 11, 25)
CITED = CitedPaper(paper_id="P-FALLBACK-W1", doi="10.48550/arxiv.2005.00001",
                   arxiv_id="2005.00001", s2_id="s2-w1", openalex_id="W9000000001",
                   available=date(2020, 5, 4))


def services(pg_url: str, tmp_path: Path, api: FakeScholarlyApi, s2_key: str = "") -> BuildServices:
    settings = Settings(_env_file=None, cache_dir=tmp_path / "cache",
                        semantic_scholar_api_key=SecretStr(s2_key))
    http = CachedHttp(None, client=api.client(), sleep=lambda s: None, max_retries=0)
    return BuildServices(settings=settings, profile=PROFILES["fast"],
                         engine=create_engine(pg_url), openalex=OpenAlexClient(http),
                         s2=SemanticScholarClient(http, api_key=s2_key),
                         crossref=CrossrefClient(http), http=http,
                         embedder=MockEmbedder(dim=768), echo=lambda line: None, today=TODAY,
                         run_id="R-01TESTCITATIONS00000000000", is_mock=True)


def edges(svc: BuildServices) -> dict[str, CitationEdgeRow]:
    with Session(svc.engine) as session:
        rows = session.scalars(select(CitationEdgeRow).where(
            CitationEdgeRow.cited_paper_id == CITED.paper_id)).all()
    return {r.citing_paper_id: r for r in rows}


def test_openalex_fallback_then_semantic_scholar_backfill(pg_url: str, tmp_path: Path) -> None:
    throttled = services(pg_url, tmp_path, FakeScholarlyApi(s2_rate_limited=True))
    state = BuildState(echo=lambda line: None)
    source, stored = fetch_citations_for(throttled, CITED, state)
    assert source == "openalex" and stored == 3
    found = edges(throttled)
    assert {e.provider for e in found.values()} == {"openalex"}
    assert not any(e.contexts_available for e in found.values())
    future = found[paper_id(doi="10.0000/fixture.citer.003")]
    assert future.date_suspect and future.citing_date == TODAY
    assert future.date_source == "openalex.publication_date"

    no_key = backfill_citations(services(pg_url, tmp_path, FakeScholarlyApi()), [CITED],
                                BuildState(echo=lambda line: None))
    assert no_key["skipped"] == "SEMANTIC_SCHOLAR_API_KEY not set"

    keyed = services(pg_url, tmp_path, FakeScholarlyApi(), s2_key="s2-test-key")
    first = backfill_citations(keyed, [CITED], BuildState(echo=lambda line: None))
    assert first["edges_enriched"] == 3 and first["edges_added"] == 2
    after = edges(keyed)
    assert len(after) == 5 and all(e.contexts_available for e in after.values())
    with_contexts = after[paper_id(doi="10.0000/fixture.citer.001")]
    assert with_contexts.has_contexts and with_contexts.context_chunk_ids
    assert with_contexts.provider == "openalex"  # the edge's discovery source is kept

    again = backfill_citations(keyed, [CITED], BuildState(echo=lambda line: None))
    assert again["edges_enriched"] == 0 and again["edges_added"] == 0
    assert again["papers_already_complete"] == 1


def test_semantic_scholar_is_preferred_when_it_answers(pg_url: str, tmp_path: Path) -> None:
    cited = CitedPaper(paper_id="P-FALLBACK-S2", doi=None, arxiv_id=None, s2_id="s2-w1",
                       openalex_id="W9000000001", available=date(2020, 5, 4))
    svc = services(pg_url, tmp_path, FakeScholarlyApi())
    source, stored = fetch_citations_for(svc, cited, BuildState(echo=lambda line: None))
    assert source == "semantic_scholar" and stored == 5
    with Session(svc.engine) as session:
        rows = session.scalars(select(CitationEdgeRow).where(
            CitationEdgeRow.cited_paper_id == "P-FALLBACK-S2")).all()
    assert all(r.provider == "semantic_scholar" and r.contexts_available for r in rows)


def test_a_citer_without_doi_arxiv_or_title_and_year_is_skipped_and_counted(
        pg_url: str, tmp_path: Path) -> None:
    """OpenAlex can list a citer with no DOI, no arXiv ID and no title or year; it cannot get
    a paper ID, so it is skipped and counted instead of stopping the build."""
    nameless: dict[str, object] = {
                "id": "https://openalex.org/W9199999999", "doi": None, "title": None,
                "publication_year": None, "publication_date": None, "authorships": [],
                "locations": [], "primary_location": {}, "best_oa_location": None,
                "cited_by_count": 0, "is_retracted": False, "type": "article"}
    api = FakeScholarlyApi(s2_rate_limited=True)
    api.openalex_citers = [*api.openalex_citers, nameless]
    svc = services(pg_url, tmp_path, api)
    state = BuildState(echo=lambda line: None)
    source, stored = fetch_citations_for(svc, CITED, state)
    assert source == "openalex" and stored == 3
    assert state.counts["citers_unidentifiable"] == 1
