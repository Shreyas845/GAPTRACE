"""D2 available_date: earliest trustworthy of arXiv v1 and provider publication dates."""

from datetime import date

from engines.e2_corpus.dates import (
    DateCandidate,
    arxiv_month_end,
    candidates_from_raw,
    resolve_available_date,
)

TODAY = date(2026, 11, 26)


def test_loftq_case_arxiv_v1_beats_the_later_venue_date() -> None:
    """LoftQ: OpenAlex reports the ICLR date 2024-05-31; arXiv v1 is 2023-10-12."""
    resolved = resolve_available_date([
        DateCandidate("openalex.publication_date", date(2024, 5, 31)),
        DateCandidate("arxiv.v1", date(2023, 10, 12)),
    ], today=TODAY)
    assert resolved.value == date(2023, 10, 12) and resolved.source == "arxiv.v1"
    assert not resolved.date_suspect


def test_a_venue_date_earlier_than_arxiv_is_kept_because_earliest_wins() -> None:
    resolved = resolve_available_date([
        DateCandidate("openalex.publication_date", date(2023, 9, 1)),
        DateCandidate("arxiv.v1", date(2023, 10, 12)),
    ], today=TODAY)
    assert resolved.value == date(2023, 9, 1)


def test_suspect_and_future_dates_never_win_over_trustworthy_ones() -> None:
    resolved = resolve_available_date([
        DateCandidate("semantic_scholar.publicationDate", date(2019, 1, 1), suspect=True),
        DateCandidate("openalex.publication_date", date(2030, 1, 1)),
        DateCandidate("openalex.publication_date", date(2021, 6, 1)),
    ], today=TODAY)
    assert resolved.value == date(2021, 6, 1) and not resolved.date_suspect


def test_only_suspect_dates_give_a_suspect_available_date() -> None:
    resolved = resolve_available_date([
        DateCandidate("openalex.publication_date", date(2020, 2, 2), suspect=True)],
        today=TODAY)
    assert resolved.value == date(2020, 2, 2) and resolved.date_suspect
    assert resolve_available_date([], today=TODAY).value is None


def test_arxiv_id_month_end_is_a_conservative_upper_bound() -> None:
    assert arxiv_month_end("2310.08659") == date(2023, 10, 31)
    assert arxiv_month_end("2402.00002v2") == date(2024, 2, 29)
    assert arxiv_month_end("cs/0701001") == date(2007, 1, 31)
    assert arxiv_month_end("not-an-id") is None


def test_candidates_from_stored_provider_records() -> None:
    raw = [{"provider": "openalex", "record": {"publication_date": "2024-05-31"}},
           {"provider": "semantic_scholar", "record": {"publicationDate": "2023-10-12",
                                                       "year": 2023}}]
    found = candidates_from_raw(raw, suspect=False)
    assert DateCandidate("openalex.publication_date", date(2024, 5, 31)) in found
    assert DateCandidate("semantic_scholar.publicationDate", date(2023, 10, 12)) in found


def test_a_january_first_placeholder_never_beats_a_later_date_of_the_same_year() -> None:
    """QLoRA: OpenAlex reports 2023-01-01 (a year-only placeholder); arXiv v1 is 2023-05-23."""
    resolved = resolve_available_date([
        DateCandidate("openalex.publication_date", date(2023, 1, 1)),
        DateCandidate("record.first_version_date", date(2023, 1, 1)),
        DateCandidate("arxiv.v1", date(2023, 5, 23)),
    ], today=TODAY)
    assert resolved.value == date(2023, 5, 23) and resolved.source == "arxiv.v1"
    assert all(c.suspect for c in resolved.candidates if c.value == date(2023, 1, 1))


def test_a_january_first_date_alone_is_kept() -> None:
    resolved = resolve_available_date([
        DateCandidate("openalex.publication_date", date(2023, 1, 1))], today=TODAY)
    assert resolved.value == date(2023, 1, 1) and not resolved.date_suspect
