"""E6 deterministic rules (Addendum 6 B1, D-163): one test per branch. The LLM gives
features; only these rules give labels. No evidence never gives NONE_FOUND_IN_SCOPE without
adequate coverage, and nothing is ever called novel."""

from datetime import date

import pytest

from core.config.e6 import E6Thresholds
from engines.e6_align.rules import (
    RULES_VERSION,
    AnticipationFeature,
    E6Coverage,
    GapLink,
    anticipation,
    gap_alignment,
)

T = E6Thresholds()
AS_OF = date(2024, 1, 1)
FACETS = ("4-bit quantization", "low-rank adapters", "single GPU")
ADEQUATE = E6Coverage(candidate_papers=8, full_text_papers=4, excluded_undated=0,
                      excluded_after_as_of=0, extraction_failed=False)


def feat(**kw: object) -> AnticipationFeature:
    base: dict[str, object] = dict(paper_id="P-1", evidence_id="E-1", quote_verified=True,
                                   overlap="full", strength="DEMONSTRATED",
                                   facets_covered=FACETS, available_date=date(2023, 5, 23),
                                   entailment=0.9, abstract_only=False,
                                   second_opinion="full")
    base.update(kw)
    return AnticipationFeature(**base)  # type: ignore[arg-type]


def test_rules_version() -> None:
    assert RULES_VERSION == "e6-rules-2"


def test_full_overlap_with_all_facets_and_results_is_anticipated() -> None:
    r = anticipation([feat()], FACETS, ADEQUATE, AS_OF, T)
    assert r.label == "ANTICIPATED" and r.paper_ids == ["P-1"] and r.evidence_ids == ["E-1"]


def test_claimed_strength_also_anticipates_but_proposed_is_only_partial() -> None:
    assert anticipation([feat(strength="CLAIMED")], FACETS, ADEQUATE, AS_OF, T).label \
        == "ANTICIPATED"
    r = anticipation([feat(strength="PROPOSED")], FACETS, ADEQUATE, AS_OF, T)
    assert r.label == "PARTIALLY_ANTICIPATED" and "strength_proposed" in r.reason_codes


def test_missing_facets_give_partial() -> None:
    r = anticipation([feat(facets_covered=("4-bit quantization",))], FACETS, ADEQUATE, AS_OF, T)
    assert r.label == "PARTIALLY_ANTICIPATED" and "facets_missing" in r.reason_codes


def test_facets_match_case_and_space_insensitively_and_unknown_facets_are_ignored() -> None:
    covered = ("4-BIT  Quantization", "Low-rank adapters", "single gpu", "made up")
    assert anticipation([feat(facets_covered=covered)], FACETS, ADEQUATE, AS_OF, T).label \
        == "ANTICIPATED"


def test_partial_overlap_is_partially_anticipated() -> None:
    r = anticipation([feat(overlap="partial")], FACETS, ADEQUATE, AS_OF, T)
    assert r.label == "PARTIALLY_ANTICIPATED"


def test_partial_overlap_covering_no_facet_does_not_count() -> None:
    r = anticipation([feat(overlap="partial", facets_covered=())], FACETS, ADEQUATE, AS_OF, T)
    assert r.label == "NONE_FOUND_IN_SCOPE"


def test_unverified_quote_never_counts() -> None:
    r = anticipation([feat(quote_verified=False, evidence_id=None)], FACETS, ADEQUATE, AS_OF, T)
    assert r.label == "NONE_FOUND_IN_SCOPE" and r.evidence_ids == []


@pytest.mark.parametrize("available", [date(2024, 1, 2), None])
def test_a_paper_after_the_as_of_or_undated_is_never_used(available: date | None) -> None:
    """Leakage rule: only papers available on or before the as_of can anticipate."""
    r = anticipation([feat(available_date=available)], FACETS, ADEQUATE, AS_OF, T)
    assert r.label == "NONE_FOUND_IN_SCOPE" and r.paper_ids == []
    assert ("excluded_after_as_of" if available else "excluded_undated") in r.reason_codes


def test_no_evidence_with_adequate_coverage_is_none_found_in_scope() -> None:
    r = anticipation([], FACETS, ADEQUATE, AS_OF, T)
    assert r.label == "NONE_FOUND_IN_SCOPE" and r.reason_codes == ["no_qualifying_quote"]


@pytest.mark.parametrize("coverage, code", [
    (E6Coverage(4, 4, 0, 0, False), "coverage_candidates"),
    (E6Coverage(8, 1, 0, 0, False), "coverage_full_text"),
    (E6Coverage(0, 0, 0, 0, False), "coverage_candidates"),
])
def test_no_evidence_with_thin_coverage_is_undetermined(coverage: E6Coverage, code: str) -> None:
    r = anticipation([], FACETS, coverage, AS_OF, T)
    assert r.label == "UNDETERMINED" and code in r.reason_codes


def test_a_failed_extraction_is_undetermined_not_none_found() -> None:
    failed = E6Coverage(8, 4, 0, 0, True)
    r = anticipation([], FACETS, failed, AS_OF, T)
    assert r.label == "UNDETERMINED" and "extraction_failed" in r.reason_codes


def test_found_evidence_stands_even_with_thin_coverage() -> None:
    r = anticipation([feat()], FACETS, E6Coverage(1, 0, 0, 0, False), AS_OF, T)
    assert r.label == "ANTICIPATED"


def test_a_claim_without_facets_needs_full_overlap_only() -> None:
    assert anticipation([feat(facets_covered=())], (), ADEQUATE, AS_OF, T).label == "ANTICIPATED"


def test_the_label_is_never_novel() -> None:
    labels = {anticipation(fs, FACETS, c, AS_OF, T).label
              for fs in ([], [feat()], [feat(overlap="partial")])
              for c in (ADEQUATE, E6Coverage(0, 0, 0, 0, True))}
    assert labels <= {"ANTICIPATED", "PARTIALLY_ANTICIPATED", "NONE_FOUND_IN_SCOPE",
                      "UNDETERMINED"}


FROZEN = {"G-1": {"C-1", "C-2"}, "G-2": {"C-3"}}


def test_direct_link_naming_a_frozen_condition_is_direct_and_grounded_when_open() -> None:
    r = gap_alignment([GapLink("G-1", "direct", ("C-2",))], FROZEN, {"G-1": "OPEN"})
    assert (r.alignment, r.outcome) == ("DIRECT", "GROUNDED")
    assert r.gap_ids == ["G-1"] and r.condition_ids == ["C-2"]


def test_direct_link_without_a_frozen_condition_does_not_count() -> None:
    r = gap_alignment([GapLink("G-1", "direct", ("C-9",))], FROZEN, {"G-1": "OPEN"})
    assert r.alignment == "NONE_FOUND" and "direct_without_condition" in r.reason_codes


def test_unknown_gap_is_ignored() -> None:
    r = gap_alignment([GapLink("G-7", "direct", ("C-1",))], FROZEN, {})
    assert r.alignment == "NONE_FOUND" and "unknown_gap" in r.reason_codes


def test_enabling_link_is_enabling() -> None:
    r = gap_alignment([GapLink("G-2", "enabling", ())], FROZEN, {"G-2": "PARTIALLY_ADDRESSED"})
    assert (r.alignment, r.outcome) == ("ENABLING", "GROUNDED")


def test_direct_wins_over_enabling() -> None:
    r = gap_alignment([GapLink("G-2", "enabling", ()), GapLink("G-1", "direct", ("C-1",))],
                      FROZEN, {"G-1": "CLOSED", "G-2": "OPEN"})
    assert r.alignment == "DIRECT" and r.gap_ids == ["G-1"]
    assert r.outcome == "TARGETS_ADDRESSED_PROBLEM"


@pytest.mark.parametrize("status, code", [("UNDETERMINED", "aligned_gap_undetermined"),
                                          (None, "aligned_gap_incomplete")])
def test_an_undetermined_or_incomplete_gap_does_not_anchor(status: str | None, code: str) -> None:
    r = gap_alignment([GapLink("G-1", "direct", ("C-1",))], FROZEN, {"G-1": status})
    assert r.alignment == "DIRECT" and r.outcome == "UNANCHORED" and code in r.reason_codes


def test_no_links_is_none_found_and_unanchored() -> None:
    r = gap_alignment([GapLink("G-1", "none", ())], FROZEN, {"G-1": "OPEN"})
    assert (r.alignment, r.outcome) == ("NONE_FOUND", "UNANCHORED")
    assert "no_aligned_gap" in r.reason_codes



# e6-rules-2 (D-183, docs/PROPOSAL_E6_RULES_2.md): the two TH-I06 cases. The features are
# copied from run R-01M8HTYAQNP9PV9YT6MM5QBASB; 0.80 is E5's frozen met_entailment.

CASE_A_FACETS = ("scale", "expense", "33B", "65B")
CASE_B_FACETS = ("controlled experiment", "model sizes", "same data", "evaluation")


def test_anticipated_entailment_reuses_the_e5_met_threshold() -> None:
    from core.config.e5 import E5Thresholds

    assert T.anticipated_entailment == E5Thresholds().met_entailment == 0.80


def test_case_a_full_feature_with_near_zero_entailment_is_partial() -> None:
    f = feat(overlap="full", strength="CLAIMED", facets_covered=CASE_A_FACETS,
             entailment=0.007108125140553905, second_opinion="full")
    r = anticipation([f], CASE_A_FACETS, ADEQUATE, AS_OF, T)
    assert r.label == "PARTIALLY_ANTICIPATED"
    assert "entailment_below_anticipated" in r.reason_codes


def test_case_b_second_opinion_partial_blocks_anticipated() -> None:
    f = feat(overlap="full", strength="DEMONSTRATED", facets_covered=CASE_B_FACETS,
             entailment=0.9798513775967661, second_opinion="partial")
    r = anticipation([f], CASE_B_FACETS, ADEQUATE, AS_OF, T)
    assert r.label == "PARTIALLY_ANTICIPATED"
    assert "second_opinion_disagreement" in r.reason_codes


@pytest.mark.parametrize("opinion", ["none", "partial"])
def test_any_disagreeing_second_opinion_blocks_anticipated(opinion: str) -> None:
    r = anticipation([feat(second_opinion=opinion)], FACETS, ADEQUATE, AS_OF, T)
    assert r.label == "PARTIALLY_ANTICIPATED"


def test_missing_second_opinion_blocks_anticipated() -> None:
    f = feat(overlap="full", strength="DEMONSTRATED", facets_covered=CASE_B_FACETS,
             entailment=0.98, second_opinion=None)
    r = anticipation([f], CASE_B_FACETS, ADEQUATE, AS_OF, T)
    assert r.label == "PARTIALLY_ANTICIPATED" and "second_opinion_missing" in r.reason_codes


def test_full_entailment_and_full_second_opinion_still_anticipate() -> None:
    r = anticipation([feat(entailment=0.9, second_opinion="full")], FACETS, ADEQUATE, AS_OF, T)
    assert r.label == "ANTICIPATED" and r.reason_codes == []


def test_one_agreeing_feature_anticipates_beside_a_blocked_one() -> None:
    blocked = feat(paper_id="P-2", evidence_id="E-2", entailment=0.1)
    r = anticipation([blocked, feat()], FACETS, ADEQUATE, AS_OF, T)
    assert r.label == "ANTICIPATED" and r.paper_ids == ["P-1"]


def test_a_caption_is_capped_at_claimed_like_e5() -> None:
    from engines.e6_align.rules import effective_strength

    assert effective_strength(feat(caption=True)) == "CLAIMED"
    assert effective_strength(feat(abstract_only=True)) == "CLAIMED"
    assert effective_strength(feat()) == "DEMONSTRATED"
    assert effective_strength(feat(strength="PROPOSED", caption=True)) == "PROPOSED"
