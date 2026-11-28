"""V1-V6, V8, V9: every branch of the deterministic E5 rules (no I/O, no models)."""

from dataclasses import replace
from datetime import date
from typing import Any

from core.config.e5 import E5Thresholds
from engines.e5_verify.rules import (
    RULES_VERSION,
    CoverageRecord,
    EvidenceFeatures,
    b1_status,
    condition_state,
    coverage_adequacy,
    effective_strength,
    gap_status,
    is_caption,
    majority,
    needs_second_opinion,
    only_coverage_blocked,
    thresholds_hash,
)

T = E5Thresholds()
GOOD_COVERAGE = CoverageRecord(full_text_papers=20, passages_per_condition={"K-1": 10},
                               sources_used=3, affecting_skips=[])
STRONG = EvidenceFeatures(
    chunk_id="C-1", paper_id="P-2", evidence_id="E-1", entailment=0.9, contradiction=0.02,
    neutral=0.08, strength="DEMONSTRATED", quote_verified=True, describes_source=False,
    scope_match=True, abstract_only=False, rerank=3.2, available_date=date(2023, 6, 1),
    cites_source=True, second_opinion="full")


def state(features: list[EvidenceFeatures], coverage: CoverageRecord = GOOD_COVERAGE,
          **flags: bool) -> tuple[str, list[str]]:
    result = condition_state("K-1", features, coverage_adequacy(coverage, T), T, **flags)
    return result.state, result.reason_codes


# --- V3 condition states ------------------------------------------------------------------

def test_met_needs_every_gate() -> None:
    assert state([STRONG])[0] == "MET"


def test_met_is_blocked_by_each_missing_gate() -> None:
    changes: list[tuple[dict[str, Any], str]] = [
        ({"entailment": 0.79}, "entailment_below_met"),
        ({"scope_match": False}, "scope_mismatch"),
        ({"second_opinion": "partial"}, "second_opinion_partial")]
    for change, reason in changes:
        s, reasons = state([replace(STRONG, **change)])
        assert s == "PARTLY_MET", (change, s)
        assert reason in reasons


def test_second_opinion_disagreement_gives_undetermined() -> None:
    s, reasons = state([replace(STRONG, second_opinion="none")])
    assert s == "UNDETERMINED" and "second_opinion_disagreement" in reasons


def test_a_missing_second_opinion_never_counts_as_agreement() -> None:
    s, reasons = state([replace(STRONG, second_opinion=None)])
    assert s == "UNDETERMINED" and "second_opinion_missing" in reasons


def test_claimed_or_proposed_evidence_is_at_most_partly_met() -> None:
    for strength in ("CLAIMED", "PROPOSED"):
        assert state([replace(STRONG, strength=strength)])[0] == "PARTLY_MET"


def test_partly_met_needs_entailment_of_at_least_the_partial_threshold() -> None:
    s, reasons = state([replace(STRONG, strength="CLAIMED", entailment=0.49)])
    assert s == "UNDETERMINED" and "entailment_below_partly" in reasons


def test_abstract_only_evidence_is_capped_at_claimed() -> None:
    capped = replace(STRONG, abstract_only=True)
    assert effective_strength(capped) == "CLAIMED"
    assert state([capped])[0] == "PARTLY_MET"


def test_self_describing_or_unverified_evidence_does_not_support() -> None:
    s, reasons = state([replace(STRONG, describes_source=True)])
    assert s == "UNDETERMINED" and "only_self_describing_evidence" in reasons
    s, _ = state([replace(STRONG, quote_verified=False, entailment=0.1)])
    assert s == "UNMET"


def test_no_supporting_evidence_with_adequate_coverage_is_unmet() -> None:
    none = replace(STRONG, strength=None, evidence_id=None, entailment=0.1,
                   second_opinion=None)
    s, reasons = state([none])
    assert s == "UNMET" and "no_supporting_evidence" in reasons
    assert state([])[0] == "UNMET"


def test_no_supporting_evidence_with_inadequate_coverage_is_undetermined() -> None:
    thin = replace(GOOD_COVERAGE, full_text_papers=3)
    s, reasons = state([], thin)
    assert s == "UNDETERMINED" and "coverage_full_text_papers:3<15" in reasons


def test_a_high_nli_score_alone_never_gives_met() -> None:
    nli_only = replace(STRONG, strength=None, evidence_id=None, entailment=0.99,
                       second_opinion=None)
    s, reasons = state([nli_only])
    assert s == "UNDETERMINED" and "nli_only_no_extracted_evidence" in reasons


def test_contradicting_evidence_is_kept_and_never_flips_the_state() -> None:
    against = replace(STRONG, chunk_id="C-9", evidence_id=None, strength=None,
                      entailment=0.01, contradiction=0.95, second_opinion=None)
    result = condition_state("K-1", [STRONG, against], coverage_adequacy(GOOD_COVERAGE, T), T)
    assert result.state == "MET" and result.counter_ids == ["C-9"]
    assert result.contradicting[0]["stance"] == "contradicts"


def test_adequacy_and_strength_follow_the_state() -> None:
    met = condition_state("K-1", [STRONG], coverage_adequacy(GOOD_COVERAGE, T), T)
    assert (met.adequacy, met.evidence_strength) == ("STRONG", "DEMONSTRATED")
    partly = condition_state("K-1", [replace(STRONG, strength="CLAIMED")],
                             coverage_adequacy(GOOD_COVERAGE, T), T)
    assert partly.adequacy == "MODERATE"
    unmet = condition_state("K-1", [], coverage_adequacy(GOOD_COVERAGE, T), T)
    assert (unmet.adequacy, unmet.evidence_strength) == ("INSUFFICIENT", "PROPOSED")
    assert "strength_not_applicable" in unmet.reason_codes


# --- Ablation switches (B5) ---------------------------------------------------------------

def test_ablation_switches_relax_exactly_one_gate() -> None:
    assert state([replace(STRONG, entailment=0.1)], use_nli=False)[0] == "MET"
    assert state([replace(STRONG, describes_source=True)], exclude_self=False)[0] == "MET"
    assert state([replace(STRONG, second_opinion=None)], use_second_opinion=False)[0] == "MET"


# --- V4 coverage --------------------------------------------------------------------------

def test_coverage_adequacy_checks_every_requirement() -> None:
    assert coverage_adequacy(GOOD_COVERAGE, T).adequate
    bad = CoverageRecord(full_text_papers=14, passages_per_condition={"K-1": 7, "K-2": 9},
                         sources_used=1, affecting_skips=["openalex: HTTP 429"])
    verdict = coverage_adequacy(bad, T)
    assert not verdict.adequate
    assert verdict.reasons == ["coverage_full_text_papers:14<15",
                               "coverage_passages:K-1:7<8", "coverage_sources:1<2",
                               "coverage_skip:openalex: HTTP 429"]


# --- V5 gap status ------------------------------------------------------------------------

def test_gap_status_branches() -> None:
    assert gap_status(["MET", "MET"]).status == "CLOSED"
    assert gap_status(["MET", "UNMET"]).status == "PARTIALLY_ADDRESSED"
    assert gap_status(["PARTLY_MET", "UNDETERMINED"]).status == "PARTIALLY_ADDRESSED"
    assert gap_status(["UNMET", "UNMET"]).status == "OPEN"
    assert gap_status(["UNMET", "UNDETERMINED"]).status == "UNDETERMINED"
    assert gap_status([]).status == "UNDETERMINED"


def test_an_unverifiable_source_quote_is_undetermined_and_invalid_at_source() -> None:
    result = gap_status(["MET"], invalid_at_source=True)
    assert result.status == "UNDETERMINED" and result.invalid_at_source
    assert result.reason_codes == ["source_quote_not_found"]


def test_conditions_not_formed_is_undetermined() -> None:
    result = gap_status([], conditions_formed=False)
    assert result.status == "UNDETERMINED"
    assert result.reason_codes == ["conditions_not_formed"]


# --- V8 retry, V9 samples -------------------------------------------------------------------

def test_retry_only_when_coverage_is_the_only_blocker() -> None:
    assert only_coverage_blocked([("UNDETERMINED", ["coverage_full_text_papers:3<15"]),
                                  ("UNMET", ["no_supporting_evidence"])])
    assert not only_coverage_blocked([("UNDETERMINED", ["second_opinion_disagreement"])])
    assert not only_coverage_blocked([("MET", [])])


def test_second_opinion_is_asked_only_for_would_be_met_or_partly_met() -> None:
    assert needs_second_opinion(replace(STRONG, second_opinion=None), T)
    assert not needs_second_opinion(replace(STRONG, strength=None, second_opinion=None), T)
    assert not needs_second_opinion(replace(STRONG, entailment=0.2, second_opinion=None), T)


def test_majority_vote_of_three_samples() -> None:
    assert majority(["DEMONSTRATED", "DEMONSTRATED", "CLAIMED"]) == ("DEMONSTRATED", True)
    assert majority(["DEMONSTRATED", "CLAIMED", None]) == (None, False)
    assert majority(["CLAIMED"]) == ("CLAIMED", True)


def test_samples_disagreement_blocks_met() -> None:
    s, reasons = state([replace(STRONG, samples_agree=False)])
    assert s == "UNDETERMINED" and "samples_disagree" in reasons


# --- B1 baseline and thresholds hash --------------------------------------------------------

def test_b1_prototype_rule() -> None:
    assert b1_status([(0.85, False)], T) == ("CLOSED", 0.85)
    assert b1_status([(0.85, True)], T) == ("PARTIALLY_ADDRESSED", 0.68)
    assert b1_status([(0.4, False), (0.55, False)], T) == ("PARTIALLY_ADDRESSED", 0.55)
    assert b1_status([(0.2, False)], T) == ("UNDETERMINED", 0.2)
    assert b1_status([], T) == ("UNDETERMINED", 0.0)


def test_the_thresholds_hash_changes_with_any_threshold() -> None:
    assert thresholds_hash(T) == thresholds_hash(E5Thresholds())
    assert thresholds_hash(T) != thresholds_hash(T.model_copy(update={"met_entailment": 0.81}))


def test_a_failed_extraction_is_undetermined_never_unmet() -> None:
    result = condition_state("K-1", [], coverage_adequacy(GOOD_COVERAGE, T), T,
                             extraction_failed=True)
    assert result.state == "UNDETERMINED" and "extraction_failed" in result.reason_codes


def test_no_second_opinion_reason_when_none_was_due() -> None:
    s, reasons = state([replace(STRONG, entailment=0.3, second_opinion=None)])
    assert s == "UNDETERMINED" and reasons[0] == "entailment_below_partly"
    assert "second_opinion_missing" not in reasons


# --- e5-rules-3 (Addendum 6 Part 0) -------------------------------------------------------

DEITSP_CAPTION = ("Table 1: Performance of DEITSP with comparisons with benchmarking methods on "
                  "TSP20, TSP50 and TSP100.")


def test_rules_version_is_bumped_for_phase_5_part_0() -> None:
    assert RULES_VERSION == "e5-rules-3"


def test_caption_quotes_are_detected() -> None:
    assert is_caption(DEITSP_CAPTION)
    for text in ("Figure 3. Accuracy over steps.", "Fig. 2: Ablation", "TABLE II: Results",
                 "  Tab. 4 - Runtime"):
        assert is_caption(text), text
    for text in ("We report results in Table 1 on TSP100.", "Tables are useful.",
                 "Figures of merit improve by 3%."):
        assert not is_caption(text), text


def test_a_caption_quote_cannot_give_demonstrated() -> None:
    """0.3, with the SY-G09 DEITSP caption: capped at CLAIMED, so at most PARTLY_MET."""
    caption = replace(STRONG, caption=True)
    assert effective_strength(caption) == "CLAIMED"
    s, reasons = state([caption])
    assert s == "PARTLY_MET" and "strength_claimed_caption" in reasons


def test_a_second_opinion_of_none_never_allows_met_or_partly_met() -> None:
    """0.4: 'none' blocks MET and PARTLY_MET even when every other gate passes."""
    for change in ({}, {"caption": True}, {"entailment": 0.6}):
        s, reasons = state([replace(STRONG, second_opinion="none", **change)])
        assert s == "UNDETERMINED" and "second_opinion_disagreement" in reasons, change
    # a 'none' on one passage does not cancel a 'full' on another passage
    other = replace(STRONG, chunk_id="C-9", evidence_id="E-9", second_opinion="none")
    assert state([STRONG, other])[0] == "MET"
