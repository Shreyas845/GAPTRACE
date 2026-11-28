"""E8 report (Addendum 6 B3): templated sections, every quote verbatim with offsets, and
export refused for any stub, mock, unverified quote or banned word in generated text."""

from datetime import date
from pathlib import Path
from typing import Any

import pymupdf

from contracts import BaseContract
from contracts.ids import run_id as new_run_id
from core.config import PROFILES
from engines.common import EngineContext
from engines.e8_report import ReportInputs, build_report, export, lint_wording, render_markdown
from tests.factories import (
    make_claim_assessment,
    make_closure_condition,
    make_condition_assessment,
    make_evidence_record,
    make_feasibility_profile,
    make_gap_object,
    make_gap_verdict,
    make_idea_profile,
    make_paper_record,
)

QUOTE = "This is the first study of the limitation sentence."


def real(record: BaseContract, **update: Any) -> Any:
    return record.model_copy(update={"is_mock": False, "producer": "engine@1.0.0", **update})


def inputs(**over: Any) -> ReportInputs:
    ev = real(make_evidence_record(), quote=QUOTE, quote_verified=True)
    support = real(make_evidence_record(), evidence_id="E-2", quote="Results improve by 3 points.")
    assessment = real(make_condition_assessment(), support_ids=["E-2"])
    records = [ev, support, assessment, real(make_gap_verdict()), real(make_gap_object()),
               real(make_closure_condition()), real(make_claim_assessment()),
               real(make_feasibility_profile())]
    base: dict[str, Any] = dict(
        records=records, idea=real(make_idea_profile()), landscape={"papers": 4},
        papers={"P-0000000000000001": make_paper_record()}, gaps=[real(make_gap_object())],
        conditions=[real(make_closure_condition())], verdicts=[real(make_gap_verdict())],
        assessments=[assessment], evidence={ev.evidence_id: ev, "E-2": support},
        incomplete_gaps={}, claims=[real(make_claim_assessment())],
        e6_details=[{"claim_id": "CL-1", "label": "UNDETERMINED",
                     "reason_codes": ["coverage_candidates"], "evidence": [],
                     "alignment": {"reason_codes": [], "gap_ids": []}}],
        feasibility=[real(make_feasibility_profile())],
        e7_details=[{"ratings": {"compute": {"rating": "SUPPORTED_BY_FACTS",
                                             "rationale": "1 sourced fact(s)."}},
                     "items": [{"id": "i1", "dimension": "compute", "label": "FACT",
                                "text": "The GPU has 8.0 GB of memory.", "source": "m:vram_gb",
                                "depends_on": [], "origin": "llm", "reason": None,
                                "proposed_label": "FACT"},
                               {"id": "i2", "dimension": "compute", "label": "HYPOTHESIS",
                                "text": "Most data is public.", "source": None,
                                "depends_on": [], "origin": "llm",
                                "reason": "fact_without_source", "proposed_label": "FACT"}],
                     "sources": {}, "measurements": {"m:vram_gb": {
                         "value": "8.0", "unit": "GB", "how": "torch", "measured_at": "t"}}}],
        evaluation_basis={"rows": 13, "human_verified": 0, "ai_drafted": 7, "confidence_1": 2,
                          "ideas": 6},
        run_info={"run_id": "R-1", "as_of": date(2026, 12, 1), "snapshot_id": "S-1",
                  "profile": "fast"})
    base.update(over)
    return ReportInputs(**base)


CTX = EngineContext(run_id=new_run_id(), as_of=date(2026, 12, 1), is_mock=False,
                    profile=PROFILES["fast"], corpus_snapshot_id="S-1")


def test_a_clean_report_exports_markdown_and_pdf_with_verbatim_quotes(tmp_path: Path) -> None:
    result = build_report(CTX, inputs())
    assert result.export_allowed, result.message
    assert not result.report.producer.endswith("-stub") and result.report.is_mock is False
    paths = export(result, tmp_path)
    assert [Path(p).name for p in paths] == ["report.md", "report.pdf"]
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert f'"{QUOTE}"' in md and "chars 0-22, verified" in md
    assert "0 HUMAN_VERIFIED" in md and "7 AI_DRAFTED" in md
    assert "anticipation UNDETERMINED" in md  # the internal label, not the contract value
    assert "Hypothesis (not a finding)" in md and "fact_without_source" in md
    assert "measured m:vram_gb = 8.0 GB" in md
    with pymupdf.open(tmp_path / "report.pdf") as pdf:
        assert "Gap verdicts" in "".join(page.get_text() for page in pdf)


def test_a_paper_quote_may_say_first_but_generated_text_may_not() -> None:
    assert build_report(CTX, inputs()).export_allowed  # QUOTE contains "first"
    bad = inputs()
    bad.e7_details[0]["items"][0]["text"] = "This is a novel use of 8.0 GB."
    result = build_report(CTX, bad)
    assert not result.export_allowed and "wording violation" in result.message


def test_open_gap_wording_is_only_allowed_beside_an_open_verdict() -> None:
    assert lint_wording(["Gap G-1: status OPEN as of 2026-12-01; an open gap."]) == []
    assert lint_wording(["This targets an open gap."])


def test_any_stub_record_refuses_export(tmp_path: Path) -> None:
    inp = inputs()
    inp.records = [*inp.records, real(make_claim_assessment(), producer="e6_align@0.1.0-stub")]
    result = build_report(CTX, inp)
    assert not result.export_allowed and "stub" in result.message
    assert export(result, tmp_path) == [] and not (tmp_path / "report.md").exists()


def test_any_mock_record_refuses_export() -> None:
    inp = inputs()
    inp.records = [*inp.records, make_evidence_record()]
    assert "mock outputs" in build_report(CTX, inp).message


def test_an_unverified_cited_quote_refuses_export() -> None:
    inp = inputs()
    inp.evidence = {**inp.evidence,
                    "E-2": inp.evidence["E-2"].model_copy(update={"quote_verified": False})}
    result = build_report(CTX, inp)
    assert not result.export_allowed and "not verified" in result.message
    assert "NOT VERIFIED" in render_markdown(result.report)


def test_an_incomplete_gap_is_reported_with_its_reason() -> None:
    result = build_report(CTX, inputs(verdicts=[], incomplete_gaps={
        "G-0000000000000001": "NoProviderAvailable: no provider answered"}))
    md = render_markdown(result.report)
    assert "incomplete, no verdict (NoProviderAvailable" in md


def test_a_quote_from_a_paper_without_a_loaded_record_names_it_once() -> None:
    from engines.e8_report import _q

    x = {"paper_title": "P-1", "paper_id": "P-1", "char_start": 0, "char_end": 5,
         "quote": "hello", "quote_verified": True}
    assert "paper P-1, chars 0-5" in _q(x) and "P-1 (P-1)" not in _q(x)
    assert "T (P-1), chars" in _q({**x, "paper_title": "T"})
