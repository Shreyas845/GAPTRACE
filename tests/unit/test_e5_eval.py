"""Part B metrics on synthetic runs (no gold files, no network)."""

from datetime import date

from core.config.e5 import E5Thresholds
from eval.e5_eval import (
    E5Target,
    RunRecord,
    ablation_status,
    e5_extra_metrics,
    false_partial_runs,
    metrics,
    undetermined_reasons,
)


def run(kind: str, gold: str, status: str | None, *, confidence: int = 2,
        invalid: bool = False, incomplete: str | None = None) -> RunRecord:
    target = E5Target("R1", kind, date(2024, 1, 1), gold, None, confidence, False)
    return RunRecord(target, status=status, invalid_at_source=invalid, incomplete=incomplete)


def test_metrics_count_n_over_n_and_any_closed_before_is_false() -> None:
    runs = [run("before", "OPEN", "CLOSED"), run("after", "PARTIALLY_ADDRESSED", "CLOSED"),
            run("after", "PARTIALLY_ADDRESSED", "PARTIALLY_ADDRESSED"),
            run("open", "OPEN", "UNDETERMINED")]
    m = metrics(runs, lambda r: r.status)
    assert m["false_closure_rate"] == "2/2 (100%)"
    assert m["closed_recall"].startswith("n/a: no gold CLOSED rows")
    assert m["coverage"] == "3/4 (75%)"
    assert m["accuracy_on_decided"] == "1/3 (33%)"


def test_partial_on_a_gold_open_run_is_a_false_partial_not_a_false_closure() -> None:
    """Definitions (D-160): false closure = CLOSED where gold is not CLOSED or on a before
    run; PARTIALLY_ADDRESSED never counts as a closure. False PARTIAL = PARTIALLY_ADDRESSED
    where gold is OPEN (every before run, and OPEN rows), counted over gold-OPEN runs."""
    runs = [run("before", "OPEN", "PARTIALLY_ADDRESSED"), run("open", "OPEN", "OPEN"),
            run("before", "OPEN", "UNDETERMINED"),
            run("after", "PARTIALLY_ADDRESSED", "PARTIALLY_ADDRESSED")]
    m = metrics(runs, lambda r: r.status)
    assert m["false_closure_rate"] == "0/0 (n/a)"
    assert m["false_partial"] == "1/3 (33%)"
    assert false_partial_runs(runs, lambda r: r.status) == ["R1 before 2024-01-01"]


def test_undetermined_reason_table_counts_undetermined_conditions_per_code() -> None:
    a = run("after", "PARTIALLY_ADDRESSED", "UNDETERMINED")
    a.details = {"conditions": [
        {"state": "UNDETERMINED", "reason_codes": ["entailment_below_partly", "x"]},
        {"state": "UNMET", "reason_codes": ["no_supporting_evidence"]},
        {"state": "UNDETERMINED", "reason_codes": ["entailment_below_partly"]}]}
    b = run("before", "OPEN", "UNDETERMINED")
    b.reason_codes = ["coverage_inadequate"]
    c = run("before", "OPEN", "OPEN")
    assert undetermined_reasons([a, b, c]) == [
        ("entailment_below_partly", 2, ["R1 after 2024-01-01"]),
        ("coverage_inadequate", 1, ["R1 before 2024-01-01"]),
        ("x", 1, ["R1 after 2024-01-01"])]


def test_groups_exclude_ineligible_incomplete_and_confidence_one() -> None:
    assert run("after", "OPEN", None, incomplete="cap").group == "excluded:incomplete"
    assert run("after", "OPEN", "UNDETERMINED", invalid=True).group == "excluded:ineligible"
    assert run("after", "OPEN", "OPEN", confidence=1).group == "confidence_1"
    assert run("after", "OPEN", "OPEN").group == "headline"


def test_extra_metrics_and_quote_verification() -> None:
    a = run("after", "PARTIALLY_ADDRESSED", "PARTIALLY_ADDRESSED")
    a.recall20, a.attribution, a.quotes = True, False, (3, 3)
    b = run("after", "PARTIALLY_ADDRESSED", "UNDETERMINED")
    b.recall20, b.quotes = False, (0, 0)
    m = e5_extra_metrics([a, b])
    assert m == {"closing_paper_recall@20": "1/2 (50%)", "evidence_attribution": "0/1 (0%)",
                 "quote_verification": "3/3 (100%)"}


def test_ablation_recomputes_from_stored_features() -> None:
    feature = {"chunk_id": "C-1", "paper_id": "P-1", "evidence_id": "E-1", "entailment": 0.3,
               "contradiction": 0.0, "neutral": 0.7, "strength": "DEMONSTRATED",
               "quote_verified": True, "describes_source": False, "scope_match": True,
               "abstract_only": False, "rerank": 1.0, "available_date": "2023-01-01",
               "cites_source": False, "second_opinion": "full", "samples_agree": True}
    details = {"coverage": {"full_text_papers": 20, "passages_per_condition": {"K-1": 10},
                            "sources_used": 3, "affecting_skips": []},
               "conditions": [{"condition_id": "K-1", "reason_codes": [],
                               "features": [feature]}]}
    t = E5Thresholds()
    assert ablation_status(details, t) == "UNDETERMINED"  # entailment 0.3 blocks support
    assert ablation_status(details, t, use_nli=False) == "CLOSED"
