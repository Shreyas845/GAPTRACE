from pathlib import Path

from adapters.http_client import CachedHttp
from adapters.scholarly import OALocation
from contracts.ids import document_id
from engines.e2_corpus.pdf_fetch import fetch_pdf, pdf_candidates
from tests.fakes.scholarly_api import FakeScholarlyApi

PDF = b"%PDF-1.7\n fixture bytes"


def make_http(api: FakeScholarlyApi, sleeps: list[float]) -> CachedHttp:
    return CachedHttp(None, client=api.client(), sleep=sleeps.append, clock=lambda: 0.0,
                      min_intervals={"arxiv.org": 3.0})


def test_candidates_are_openalex_oa_first_then_arxiv() -> None:
    locations = [OALocation(landing_url="https://publisher.example.org/p",
                            pdf_url="https://publisher.example.org/p.pdf", license="cc-by",
                            version_type="publisher", source_name="Fixture Journal"),
                 OALocation(landing_url="https://repo.example.org/p", pdf_url=None)]
    candidates = pdf_candidates(locations, "2005.00001")
    assert [c.pdf_url for c in candidates] == ["https://publisher.example.org/p.pdf",
                                               "https://arxiv.org/pdf/2005.00001"]
    assert candidates[0].source == "openalex" and candidates[0].license == "cc-by"
    assert candidates[1].source == "arxiv" and candidates[1].version_type == "preprint"
    assert candidates[1].landing_url == "https://arxiv.org/abs/2005.00001"


def test_no_open_access_location_means_no_candidate() -> None:
    assert pdf_candidates([], None) == []


def test_fetch_falls_back_past_non_pdf_and_records_provenance(tmp_path: Path) -> None:
    api = FakeScholarlyApi(pdfs={"https://arxiv.org/pdf/2005.00001": PDF})
    candidates = pdf_candidates([OALocation(landing_url="https://publisher.example.org/p",
                                            pdf_url="https://publisher.example.org/p.pdf")],
                                "2005.00001")
    outcome = fetch_pdf("P-1", candidates, make_http(api, []), tmp_path, existing=[])
    assert outcome.status == "ok"
    assert outcome.document_id == document_id(PDF)
    assert outcome.path is not None and outcome.path.read_bytes() == PDF
    first, second = outcome.attempts
    assert first["status"] == "not_pdf" and first["pdf_url"].endswith("p.pdf")
    assert second["status"] == "ok" and second["sha256"] and second["access_date"]
    assert second["landing_url"] == "https://arxiv.org/abs/2005.00001"
    assert second["version_type"] == "preprint"


def test_fetch_is_idempotent_and_same_bytes_same_document(tmp_path: Path) -> None:
    api = FakeScholarlyApi(pdfs={"https://arxiv.org/pdf/2005.00001": PDF})
    http = make_http(api, [])
    candidates = pdf_candidates([], "2005.00001")
    first = fetch_pdf("P-1", candidates, http, tmp_path, existing=[])
    again = fetch_pdf("P-1", candidates, http, tmp_path, existing=first.attempts)
    assert again.status == "ok" and again.document_id == first.document_id
    assert again.attempts == [] and api.hits("arxiv.org") == 1


def test_arxiv_requests_are_spaced_three_seconds_apart(tmp_path: Path) -> None:
    api = FakeScholarlyApi(pdfs={"https://arxiv.org/pdf/2005.00001": PDF,
                                 "https://arxiv.org/pdf/2109.00004": PDF + b"2"})
    sleeps: list[float] = []
    http = make_http(api, sleeps)
    fetch_pdf("P-1", pdf_candidates([], "2005.00001"), http, tmp_path, existing=[])
    fetch_pdf("P-2", pdf_candidates([], "2109.00004"), http, tmp_path, existing=[])
    assert sleeps == [3.0]


def test_all_candidates_failing_is_reported(tmp_path: Path) -> None:
    api = FakeScholarlyApi()
    outcome = fetch_pdf("P-1", pdf_candidates([], "2999.99999"), make_http(api, []), tmp_path,
                        existing=[])
    assert outcome.status == "failed" and outcome.document_id is None
    assert outcome.attempts[0]["status"] in {"not_pdf", "http_error"}
