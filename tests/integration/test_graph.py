"""The LangGraph workflow on mocks, without the database."""

from datetime import date
from pathlib import Path

import pytest

from contracts import ClaimAssessment, ClosureCondition, FeasibilityProfile, GapVerdict, PaperRole
from contracts.enums import GapStatus
from engines.e5_verify import aggregate
from orchestration.runner import RunOutcome, run_pipeline
from tests.factories import ALL_FACTORIES

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
ALL_TYPES = {type(f()).__name__ for f in ALL_FACTORIES}


def run(tmp_path: Path, idea: str = "idea_rag.txt") -> RunOutcome:
    return run_pipeline(
        idea_text=(FIXTURES / idea).read_text(encoding="utf-8"),
        as_of=date(2026, 12, 1), profile="fast", runs_dir=tmp_path,
        mock_corpus_dir=FIXTURES / "papers", store_db=False)


@pytest.mark.parametrize("idea", ["idea_rag.txt", "idea_supply_chain.txt"])
def test_every_contract_type_is_produced_and_flagged_mock(tmp_path: Path, idea: str) -> None:
    outcome = run(tmp_path, idea)
    assert {type(r).__name__ for r in outcome.records} == ALL_TYPES
    assert all(r.is_mock for r in outcome.records)
    assert all(r.run_id == outcome.run_id for r in outcome.records)


def test_e8_refuses_export_of_mock_outputs(tmp_path: Path) -> None:
    outcome = run(tmp_path)
    assert outcome.export_allowed is False
    assert "mock outputs are excluded from reports" in outcome.export_message
    assert outcome.report.export_paths == []


def test_retry_loop_runs_at_most_two_extra_rounds(tmp_path: Path) -> None:
    outcome = run(tmp_path)
    verdicts = [r for r in outcome.records if isinstance(r, GapVerdict)]
    assert max(v.search_rounds for v in verdicts) == 2
    final = outcome.final_verdicts
    stuck = [v for v in final if v.status == GapStatus.UNDETERMINED]
    resolved = [v for v in final if v.status != GapStatus.UNDETERMINED]
    assert stuck and all(v.search_rounds == 2 for v in stuck)
    assert resolved


def test_conditions_freeze_before_closure_candidate_retrieval(tmp_path: Path) -> None:
    outcome = run(tmp_path)
    frozen = [c.frozen_at for c in outcome.records if isinstance(c, ClosureCondition)]
    closure_roles = [r.created_at for r in outcome.records
                     if isinstance(r, PaperRole) and r.role == "CLOSURE_CANDIDATE"]
    assert frozen and closure_roles
    assert all(f is not None for f in frozen)
    assert max(f for f in frozen if f is not None) <= min(closure_roles)


def test_gap_status_comes_only_from_the_aggregate_rule(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(aggregate, "aggregate_gap_status",
                        lambda conditions, assessments: GapStatus.CLOSED)
    outcome = run(tmp_path)
    assert {v.status for v in outcome.records if isinstance(v, GapVerdict)} == {"CLOSED"}


def test_e6_and_e7_both_run_on_every_claim(tmp_path: Path) -> None:
    outcome = run(tmp_path)
    claims = {c.claim_id for c in outcome.idea.claims}
    assessed = {r.claim_id for r in outcome.records if isinstance(r, ClaimAssessment)}
    feasible = {r.claim_id for r in outcome.records if isinstance(r, FeasibilityProfile)}
    assert claims and assessed == claims and feasible == claims
