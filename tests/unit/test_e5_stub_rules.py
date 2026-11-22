"""Phase 1 stub rules (DECISIONS D-061). The full truth table arrives in Phase 4."""

from contracts import ConditionAssessment
from contracts.enums import ConditionState, EvidenceAdequacy, GapStatus
from engines.e5_verify.aggregate import aggregate_gap_status
from engines.e5_verify.assess import assess_condition_state
from tests.factories import make_closure_condition, make_condition_assessment


def assessment(state: str, adequacy: str = "MODERATE") -> ConditionAssessment:
    return make_condition_assessment().model_copy(update={"state": state, "adequacy": adequacy})


def test_no_assessments_is_undetermined_never_open() -> None:
    assert aggregate_gap_status([make_closure_condition()], []) == GapStatus.UNDETERMINED


def test_undetermined_condition_gives_undetermined() -> None:
    cond = make_closure_condition()
    assert aggregate_gap_status([cond], [assessment("UNDETERMINED")]) == GapStatus.UNDETERMINED


def test_partly_met_gives_partially_addressed() -> None:
    cond = make_closure_condition()
    status = aggregate_gap_status([cond], [assessment("PARTLY_MET")])
    assert status == GapStatus.PARTIALLY_ADDRESSED


def test_all_required_met_gives_closed() -> None:
    cond = make_closure_condition()
    assert aggregate_gap_status([cond], [assessment("MET")]) == GapStatus.CLOSED


def test_unmet_on_insufficient_evidence_is_not_open() -> None:
    cond = make_closure_condition()
    status = aggregate_gap_status([cond], [assessment("UNMET", adequacy="INSUFFICIENT")])
    assert status == GapStatus.UNDETERMINED


def test_unmet_on_adequate_evidence_is_open() -> None:
    cond = make_closure_condition()
    assert aggregate_gap_status([cond], [assessment("UNMET", "STRONG")]) == GapStatus.OPEN


def test_stub_assess_never_returns_met() -> None:
    none = assess_condition_state(evidence_count=0, any_full_text=False)
    many = assess_condition_state(evidence_count=5, any_full_text=True)
    assert none.state == ConditionState.UNDETERMINED
    assert none.adequacy == EvidenceAdequacy.INSUFFICIENT
    assert many.state == ConditionState.PARTLY_MET
    assert many.adequacy == EvidenceAdequacy.STRONG
