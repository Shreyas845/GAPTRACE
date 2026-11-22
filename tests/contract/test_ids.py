"""ID function tests. See docs/PLAN.md section 9, Phase 0 "Done when": IDs are
deterministic."""

from contracts.ids import (
    chunk_id,
    condition_id,
    document_id,
    evidence_id,
    gap_id,
    paper_id,
    run_id,
)


def test_paper_id_deterministic_by_doi():
    a = paper_id(doi="10.1234/ABC")
    b = paper_id(doi="10.1234/abc")  # case-insensitive normalization
    c = paper_id(doi="10.9999/different")
    assert a == b
    assert a != c
    assert a.startswith("P-")
    assert len(a) == len("P-") + 16


def test_paper_id_prefers_doi_over_arxiv_and_title():
    a = paper_id(doi="10.1234/abc", arxiv_id="2101.00001", title="Title", year=2021)
    b = paper_id(doi="10.1234/abc")
    assert a == b


def test_paper_id_falls_back_to_arxiv_then_title_year():
    a = paper_id(arxiv_id="2101.00001", title="Title", year=2021)
    b = paper_id(arxiv_id="2101.00001")
    assert a == b

    c = paper_id(title="Some Title", year=2020)
    d = paper_id(title="  some   title  ", year=2020)  # normalized whitespace/case
    assert c == d


def test_paper_id_requires_at_least_one_key():
    import pytest

    with pytest.raises(ValueError):
        paper_id()


def test_document_id_deterministic_on_bytes():
    a = document_id(b"%PDF-1.4 fake bytes")
    b = document_id(b"%PDF-1.4 fake bytes")
    c = document_id(b"different bytes")
    assert a == b
    assert a != c
    assert a.startswith("D-")


def test_chunk_id_deterministic():
    a = chunk_id("D-abc", 0, 100, "chunker-1.0")
    b = chunk_id("D-abc", 0, 100, "chunker-1.0")
    c = chunk_id("D-abc", 0, 101, "chunker-1.0")
    assert a == b
    assert a != c
    assert a.startswith("C-")


def test_evidence_id_deterministic():
    a = evidence_id("C-abc", "FUTURE_WORK", 0, 30, "extractor-1.0")
    b = evidence_id("C-abc", "FUTURE_WORK", 0, 30, "extractor-1.0")
    c = evidence_id("C-abc", "LIMITATION", 0, 30, "extractor-1.0")
    assert a == b
    assert a != c
    assert a.startswith("E-")


def test_gap_id_order_independent_but_content_sensitive():
    a = gap_id(["E-2", "E-1"], "formation-1.0")
    b = gap_id(["E-1", "E-2"], "formation-1.0")
    c = gap_id(["E-1", "E-3"], "formation-1.0")
    assert a == b  # sorted member evidence IDs
    assert a != c
    assert a.startswith("G-")


def test_condition_id_deterministic_and_normalized():
    a = condition_id("G-abc", "Must show X on Y", 1)
    b = condition_id("G-abc", "  must   show x on y  ", 1)
    c = condition_id("G-abc", "Must show X on Y", 2)
    assert a == b
    assert a != c
    assert a.startswith("K-")


def test_run_id_is_time_sortable_ulid_and_unique():
    a = run_id()
    b = run_id()
    assert a.startswith("R-")
    assert b.startswith("R-")
    assert a != b
    assert a <= b  # ULIDs are lexicographically time-sortable
