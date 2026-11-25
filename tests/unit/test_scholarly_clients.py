from datetime import date
from pathlib import Path

import pytest

from adapters.http_client import CachedHttp
from adapters.scholarly.crossref import CrossrefClient
from adapters.scholarly.ids import extract_arxiv_id, normalize_doi, normalize_title
from adapters.scholarly.openalex import OpenAlexClient
from adapters.scholarly.semantic_scholar import SemanticScholarClient, assess_citing_date
from tests.fakes.scholarly_api import FakeScholarlyApi

TODAY = date(2026, 11, 23)


def http_for(api: FakeScholarlyApi, tmp_path: Path) -> CachedHttp:
    return CachedHttp(tmp_path / "http", client=api.client(), sleep=lambda s: None)


def test_normalizers() -> None:
    assert normalize_doi("https://doi.org/10.0000/FIXTURE.Journal.002") == \
        "10.0000/fixture.journal.002"
    assert normalize_doi("doi:10.1234/AB ") == "10.1234/ab"
    assert normalize_doi("10.1/too-short-registrant") is None
    assert normalize_doi("not a doi") is None
    assert extract_arxiv_id("https://arxiv.org/abs/2109.00004v2") == "2109.00004"
    assert extract_arxiv_id("10.48550/arXiv.2005.00001") == "2005.00001"
    assert extract_arxiv_id("arXiv:2004.12832") == "2004.12832"
    assert normalize_title("Fixture Study of Retrieval-Augmented  Readers!") == \
        "fixture study of retrieval augmented readers"


def test_openalex_search_parses_works(tmp_path: Path) -> None:
    api = FakeScholarlyApi()
    client = OpenAlexClient(http_for(api, tmp_path), contact_email="")
    papers = client.search("retrieval readers", year=2021, limit=10)
    assert [p.openalex_id for p in papers] == ["W9000000002", "W9000000003", "W9000000004"]
    journal, closed, preprint = papers
    assert journal.doi == "10.0000/fixture.journal.002"
    assert journal.publication_status == "published"
    assert journal.oa_locations[0].version_type == "publisher"
    assert journal.oa_locations[0].license == "cc-by"
    assert closed.is_retracted is True and closed.oa_locations == []
    assert preprint.arxiv_id == "2109.00004"
    assert preprint.publication_status == "preprint"
    assert preprint.citation_counts == {"openalex": 1}
    request = api.requests[0]
    assert request.url.params["filter"] == "publication_year:2021"
    assert "mailto" not in request.url.params


def test_openalex_abstract_is_rebuilt_from_inverted_index(tmp_path: Path) -> None:
    api = FakeScholarlyApi()
    (paper,) = OpenAlexClient(http_for(api, tmp_path)).search("x", year=2020, limit=5)
    assert paper.abstract == "We study readers for retrieved passages readers too."
    assert paper.arxiv_id == "2005.00001"
    assert paper.authors == ["Ada Fixture", "Bo Testcase"]


def test_openalex_contact_email_and_key_are_sent_but_key_not_cached(tmp_path: Path) -> None:
    api = FakeScholarlyApi()
    client = OpenAlexClient(http_for(api, tmp_path), contact_email="team@example.org",
                            api_key="oa-secret")
    client.search("x", year=2020, limit=5)
    assert api.requests[0].url.params["mailto"] == "team@example.org"
    assert api.requests[0].url.params["api_key"] == "oa-secret"
    stored = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "http").rglob("*.json"))
    assert "oa-secret" not in stored


def test_openalex_lookup_by_arxiv_and_missing(tmp_path: Path) -> None:
    client = OpenAlexClient(http_for(FakeScholarlyApi(), tmp_path))
    found = client.work_by_arxiv("2109.00004")
    assert found is not None and found.openalex_id == "W9000000004"
    assert client.work_by_doi("10.0000/does.not.exist") is None


def test_openalex_without_key_fetches_one_page_and_counts_truncation(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from adapters.scholarly import openalex

    monkeypatch.setattr(openalex, "MAX_PER_PAGE", 2)  # one page holds 2 of the 3 citers
    api = FakeScholarlyApi()
    client = OpenAlexClient(http_for(api, tmp_path))
    works = client.citing_works("W9000000001", limit=10)
    assert len(works) == 2 and len(api.requests) == 1
    assert "cursor" not in api.requests[0].url.params
    assert client.truncated_queries == 1


def test_openalex_with_key_uses_cursor_paging(tmp_path: Path) -> None:
    api = FakeScholarlyApi()
    OpenAlexClient(http_for(api, tmp_path), api_key="k").citing_works("W9000000001", limit=10)
    assert api.requests[0].url.params["cursor"] == "*"


def test_openalex_citing_works_uses_the_cites_filter(tmp_path: Path) -> None:
    api = FakeScholarlyApi()
    works = OpenAlexClient(http_for(api, tmp_path)).citing_works("W9000000001", limit=10)
    assert [w.openalex_id for w in works] == ["W9100000001", "W9100000002", "W9100000003"]
    assert api.requests[0].url.params["filter"] == "cites:W9000000001"
    assert works[1].arxiv_id == "2108.00022"


def test_semantic_scholar_search_and_key_header(tmp_path: Path) -> None:
    api = FakeScholarlyApi()
    client = SemanticScholarClient(http_for(api, tmp_path), api_key="s2-secret")
    papers = client.search("readers", year=2020, limit=10)
    assert {p.s2_id for p in papers} == {"s2-w1", "s2-other"}
    first = next(p for p in papers if p.s2_id == "s2-w1")
    assert first.doi == "10.48550/arxiv.2005.00001" and first.arxiv_id == "2005.00001"
    assert first.citation_counts == {"semantic_scholar": 15}
    assert api.requests[0].headers["x-api-key"] == "s2-secret"


def test_semantic_scholar_unauthenticated_sends_no_key_header(tmp_path: Path) -> None:
    api = FakeScholarlyApi()
    SemanticScholarClient(http_for(api, tmp_path)).search("readers", year=2020, limit=10)
    assert "x-api-key" not in api.requests[0].headers


def test_semantic_scholar_batch_lookup(tmp_path: Path) -> None:
    client = SemanticScholarClient(http_for(FakeScholarlyApi(), tmp_path))
    found = client.batch(["DOI:10.48550/arxiv.2005.00001", "ARXIV:2103.00002", "DOI:10.9/none"])
    assert [p.s2_id if p else None for p in found] == ["s2-w1", "s2-w2-preprint", None]


def test_citing_dates_are_capped_and_flagged() -> None:
    cited = date(2020, 5, 4)
    assert assess_citing_date("2021-02-01", 2021, cited, TODAY)[:3] == \
        (date(2021, 2, 1), "semantic_scholar.publicationDate", False)
    future = assess_citing_date("2031-01-01", 2031, cited, TODAY)
    assert future[0] == TODAY and future[2] is True
    early = assess_citing_date("2019-01-01", 2019, cited, TODAY)
    assert early[0] == date(2019, 1, 1) and early[2] is True
    year_only = assess_citing_date(None, 2021, cited, TODAY)
    assert year_only[:3] == (date(2021, 12, 31), "semantic_scholar.year", False)
    assert assess_citing_date(None, None, cited, TODAY)[:3] == (None, None, True)


def test_citations_sorted_contexts_first_with_date_flags(tmp_path: Path) -> None:
    client = SemanticScholarClient(http_for(FakeScholarlyApi(), tmp_path))
    edges = client.citations("s2-w1", limit=1000, cited_date=date(2020, 5, 4), today=TODAY)
    # Contexts first; within that, trusted dates before suspect ones; newest first.
    assert [e.citing.s2_id for e in edges] == ["s2-c5", "s2-c1", "s2-c3", "s2-c4", "s2-c2"]
    by_id = {e.citing.s2_id: e for e in edges}
    assert by_id["s2-c3"].date_suspect and by_id["s2-c3"].citing.published_date == TODAY
    assert by_id["s2-c4"].date_suspect
    assert not by_id["s2-c1"].date_suspect and by_id["s2-c1"].contexts[0].startswith("We build")
    assert by_id["s2-c1"].date_source == "semantic_scholar.publicationDate"


def test_citations_page_up_to_the_configured_limit(tmp_path: Path) -> None:
    api = FakeScholarlyApi()
    client = SemanticScholarClient(http_for(api, tmp_path), page_size=2)
    edges = client.citations("s2-w1", limit=3, cited_date=None, today=TODAY)
    assert len(edges) == 3
    assert [r.url.params["offset"] for r in api.requests] == ["0", "2"]


def test_crossref_retraction_license_and_missing(tmp_path: Path) -> None:
    client = CrossrefClient(http_for(FakeScholarlyApi(), tmp_path), contact_email="")
    retracted = client.work("10.0000/fixture.journal.003")
    assert retracted is not None and retracted.is_retracted is True
    normal = client.work("10.0000/FIXTURE.journal.002")
    assert normal is not None and normal.is_retracted is False
    assert normal.license_url == "https://creativecommons.org/licenses/by/4.0/"
    assert normal.published_date == date(2021, 3, 15)
    assert client.work("10.0000/missing") is None
