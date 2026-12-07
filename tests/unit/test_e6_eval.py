"""E6 eval scoring (Addendum 6 C2): references, filling from a run, and n/N metrics."""

from typing import Any

from contracts import PaperRecord
from eval.e6_eval import E6IdeaResult, e6_metrics, fill_from_run, paper_refs
from tests.factories import make_paper_record


def make_paper(**kw: str) -> PaperRecord:
    return make_paper_record().model_copy(update=kw)


def test_paper_refs_strip_the_arxiv_version_and_lowercase() -> None:
    p = make_paper(arxiv_id="2305.14314v2", doi="10.48550/arXiv.2305.14314")
    assert paper_refs(p) == {"arxiv:2305.14314", "doi:10.48550/arxiv.2305.14314"}


def test_fill_from_run_reads_only_e6_details_and_names_papers() -> None:
    p = make_paper(arxiv_id="2305.14314")
    res = E6IdeaResult("TH-I04", "ANTICIPATED", known_paper="arxiv:2305.14314")
    details: list[dict[str, Any]] = [
        {"engine": "e7_feasibility", "claim_id": "c0", "label": "x"},
        {"engine": "e6_align", "claim_id": "c1", "label": "ANTICIPATED",
         "anticipating_paper_ids": [p.paper_id, "P-unknown"],
         "alignment": {"label": "NONE_FOUND", "gap_ids": []}},
    ]
    fill_from_run(res, "R-1", [p], details)
    assert res.labels == [("c1", "ANTICIPATED")] and res.anticipation_hit
    assert res.known_in_candidates is False  # no COMPETITOR role in the records


def test_metrics_count_completed_ideas_and_failures_apart() -> None:
    hit = E6IdeaResult("A", "ANTICIPATED", known_paper="arxiv:1", named=["arxiv:1"],
                       labels=[("c", "ANTICIPATED")], known_in_snapshot=True)
    miss = E6IdeaResult("B", "ANTICIPATED", known_paper="arxiv:2",
                        labels=[("c", "UNDETERMINED: low coverage")])
    gap = E6IdeaResult("C", "GAP_TARGETING", target_source="arxiv:3",
                       aligned_sources=["arxiv:3"], labels=[("c", "PARTIALLY_ANTICIPATED")],
                       human_verified=True)
    failed = E6IdeaResult("D", "ANTICIPATED", known_paper="arxiv:4", failure="budget")
    m = e6_metrics([hit, miss, gap, failed])
    assert m["anticipation_recall"] == (1, 2)
    assert m["any_anticipation_label_on_anticipated"] == (1, 2)
    assert m["known_paper_in_snapshot"] == (1, 2)
    assert m["gap_link"] == (1, 1) and m["false_anticipation"] == (0, 1)
    assert m["incomplete_runs"] == (1, 4) and m["human_verified_ideas"] == (1, 4)


def test_an_e6_extraction_failure_makes_the_idea_incomplete_not_a_miss() -> None:
    res = E6IdeaResult("TH-I04", "ANTICIPATED", known_paper="arxiv:2305.14314")
    details: list[dict[str, Any]] = [
        {"engine": "e6_align", "claim_id": "c1", "label": "UNDETERMINED",
         "failure": "NoProviderAvailable: all keys retired", "anticipating_paper_ids": [],
         "alignment": {"label": "NONE_FOUND", "gap_ids": []}}]
    fill_from_run(res, "R-1", [], details)
    assert res.failure and "E6 extraction failed" in res.failure
    m = e6_metrics([res])
    assert m["anticipation_recall"] == (0, 0) and m["incomplete_runs"] == (1, 1)


def test_papers_referenced_by_a_run_are_listed_and_missing_ones_reported() -> None:
    """D-184: run folders hold no PaperRecords. Scoring without them must not pass silently
    as a miss: the referenced papers are listed, and those without a record are reported."""
    from contracts import PaperRole
    from eval.e6_eval import run_paper_ids
    from tests.factories import make_gap_object, make_paper_role

    known = make_paper(arxiv_id="2305.14314")
    role = make_paper_role().model_copy(update={"paper_id": known.paper_id, "role": "COMPETITOR"})
    gap = make_gap_object().model_copy(update={"source_paper_ids": ["P-gapsource"]})
    details: list[dict[str, Any]] = [
        {"engine": "e6_align", "claim_id": "c1", "label": "PARTIALLY_ANTICIPATED",
         "anticipating_paper_ids": [known.paper_id],
         "alignment": {"label": "NONE_FOUND", "gap_ids": []}}]
    assert isinstance(role, PaperRole)
    assert run_paper_ids([role, gap], details) == {known.paper_id, "P-gapsource"}
    res = E6IdeaResult("TH-I04", "ANTICIPATED", known_paper="arxiv:2305.14314")
    fill_from_run(res, "R-1", [role, gap], details)  # no PaperRecords: nothing can be named
    assert res.missing_papers == sorted({known.paper_id, "P-gapsource"})
    full = E6IdeaResult("TH-I04", "ANTICIPATED", known_paper="arxiv:2305.14314")
    fill_from_run(full, "R-1", [role, gap, known], details)
    assert full.known_in_candidates and full.anticipation_hit
    assert full.missing_papers == ["P-gapsource"]


def test_only_anticipated_and_gap_targeting_ideas_are_in_scope(tmp_path: Any) -> None:
    """D-184: a PARTIALLY_ANTICIPATED idea is not in the E6 eval scope, so eval-e6 never runs
    it (TH-I03 was started by mistake when this filter let other types through)."""
    from eval.e6_eval import eval_ideas

    header = "idea_id,labeler,domain,idea_text,idea_type,anticipating_paper_id,target_row_id,notes"
    text = '"One sentence here. Two sentences here. Three sentences here."'
    (tmp_path / "ideas_tester.csv").write_text("\n".join([
        header,
        f"A1,Tester,nlp,{text},ANTICIPATED,arXiv:2305.14314,,n",
        f"P1,Tester,scm,{text},PARTIALLY_ANTICIPATED,,,n",
        f"P2,Tester,scm,{text},PARTIALLY_ANTICIPATED,arXiv:1803.08475,,n",
        f"G1,Tester,nlp,{text},GAP_TARGETING,,,n"]) + "\n", encoding="utf-8")
    assert [r.idea_id for r in eval_ideas(tmp_path)] == ["A1"]
