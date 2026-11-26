"""Part A: gap formation from verified GAP_SOURCE evidence and from a quote (no status)."""

from datetime import date

from contracts import EvidenceRecord, PaperRecord, PaperRole
from contracts.ids import evidence_id
from engines.e5_verify.formation import (
    FORMATION_VERSION,
    form_gaps,
    gap_from_quote,
)
from tests.unit.test_e4 import CANONICAL, CTX, PROV, chunks, text_of

PAPER = PaperRecord(paper_id="P-1", title="Fixture paper", first_version_date=date(2024, 5, 31),
                    **PROV)
ROLE = PaperRole(paper_id="P-1", role="GAP_SOURCE", reason="test", **PROV)


def evidence(quote: str, kind: str = "GAP_EXPLICIT", verified: bool = True,
             rationale: str | None = None) -> EvidenceRecord:
    start = CANONICAL.index(quote)
    chunk = next(c for c in chunks() if c.char_start <= start < c.char_end)
    return EvidenceRecord(
        evidence_id=evidence_id(chunk.chunk_id, kind, start, start + len(quote), "x"),
        paper_id="P-1", chunk_id=chunk.chunk_id, evidence_type=kind, quote=quote,
        char_start=start, char_end=start + len(quote), quote_verified=verified,
        abstract_only=False, rationale=rationale, extractor_version="x", confidence=0.9,
        **PROV)


def test_one_gap_per_distinct_candidate_with_t0_from_the_available_date() -> None:
    a = evidence("We leave passage compression to future work.")
    b = evidence("The approach did not consider multilingual queries.", "GAP_IMPLICIT",
                 rationale="Only English queries were evaluated.")
    gaps = form_gaps(CTX, [a, b], {"P-1": PAPER}, [ROLE],
                     available_dates={"P-1": date(2023, 10, 12)})
    assert len(gaps) == 2
    by_statement = {g.statement: g for g in gaps}
    explicit = by_statement["We leave passage compression to future work."]
    implicit = by_statement["Only English queries were evaluated."]  # the restatement
    assert implicit.evidence_ids == [b.evidence_id]
    assert explicit.t0 == date(2023, 10, 12)  # available_date, not the venue date
    assert all(g.is_mock == CTX.is_mock for g in gaps)  # not a stub: follows the run
    assert not hasattr(explicit, "status")


def test_unverified_or_non_gap_evidence_never_forms_a_gap_and_ids_are_stable() -> None:
    good = evidence("We leave passage compression to future work.")
    unverified = evidence("The approach did not consider multilingual queries.",
                          verified=False)
    result = evidence("We evaluate on two benchmarks and report accuracy.", "RESULT")
    first = form_gaps(CTX, [good, unverified, result], {"P-1": PAPER}, [ROLE])
    again = form_gaps(CTX, [result, good], {"P-1": PAPER}, [ROLE])
    assert [g.evidence_ids for g in first] == [[good.evidence_id]]
    assert [g.gap_id for g in first] == [g.gap_id for g in again]
    assert first[0].t0 == date(2024, 5, 31)  # no resolved date: the record's date


def test_near_duplicate_candidates_of_one_paper_merge_into_one_gap() -> None:
    a = evidence("We leave passage compression to future work.")
    b = evidence("We leave passage compression to future work.", "FUTURE_WORK")
    (gap,) = form_gaps(CTX, [a, b], {"P-1": PAPER}, [ROLE])
    assert sorted(gap.evidence_ids) == sorted([a.evidence_id, b.evidence_id])
    assert gap.corroboration_count == 2


def test_gap_from_a_quote_verifies_it_against_canonical_text() -> None:
    quote = "Our reader processes every passage at full length."
    found = gap_from_quote(CTX, PAPER, chunks(), text_of, quote,
                           t0=date(2023, 10, 12), origin="row TG1")
    assert found.evidence is not None and found.evidence.quote_verified
    assert CANONICAL[found.evidence.char_start:found.evidence.char_end] == \
        found.evidence.quote
    assert found.gap.evidence_ids == [found.evidence.evidence_id]
    assert found.gap.eligible and found.gap.t0 == date(2023, 10, 12)
    assert FORMATION_VERSION in (found.gap.eligibility_reason or "")
    short = gap_from_quote(CTX, PAPER, chunks(), text_of,
                           "We leave passage compression to future work.",
                           t0=date(2023, 10, 12), origin="row TG1")
    assert not short.gap.eligible  # 7 words: below the specificity threshold


def test_a_quote_not_in_the_paper_forms_an_ineligible_gap_without_evidence() -> None:
    missing = gap_from_quote(CTX, PAPER, chunks(), text_of,
                             "We never tried the reader on tables at all.",
                             t0=date(2023, 10, 12), origin="row TG2")
    assert missing.evidence is None and missing.gap.evidence_ids == []
    assert not missing.gap.eligible
    assert missing.gap.eligibility_reason == "source quote not found in canonical text"


def test_a_small_caps_quote_is_located_case_folded_and_flagged() -> None:
    found = gap_from_quote(CTX, PAPER, chunks(), text_of,
                           "OUR READER PROCESSES EVERY PASSAGE AT FULL LENGTH.",
                           t0=date(2023, 10, 12), origin="row TG3")
    assert found.evidence is not None and found.case_folded
    assert found.evidence.quote == "Our reader processes every passage at full length."
    assert found.gap.eligible
