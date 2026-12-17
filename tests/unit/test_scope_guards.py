"""Scope guards in E8 (off by default) and the idea-snapshot query plan."""

from __future__ import annotations

from typing import Any

from engines.e8_report import OUT_OF_SCOPE, build_report, render_markdown
from tests.unit.test_e8_report import CTX, inputs, real

GUARDS = {"min_closeness": -6.5, "min_relevance": -9.5}


def _e7(relevance: float) -> dict[str, Any]:
    from tests.factories import make_evidence_record
    ev = real(make_evidence_record(), evidence_id="E-9", quote="Training takes 2 GPU hours.",
              quote_verified=True)
    details = {"ratings": {"compute": {"rating": "SUPPORTED_BY_FACTS", "rationale": "1 fact."}},
               "items": [{"id": "i1", "dimension": "compute", "label": "FACT",
                          "text": "Training takes 2 GPU hours.", "source": "q1",
                          "depends_on": [], "origin": "llm", "reason": None,
                          "proposed_label": "FACT"}],
               "sources": {"q1": {"evidence_id": "E-9", "paper_id": ev.paper_id,
                                  "quote": ev.quote, "char_start": 0, "char_end": 10,
                                  "quote_verified": True}},
               "measurements": {}, "fact_relevance": {"q1": relevance}}
    return {"e7_details": [details], "evidence": {"E-9": ev}}


def _sections(result: Any) -> dict[str, Any]:
    return {s["title"]: s["items"] for s in result.report.sections}


def test_without_guards_the_report_is_unchanged() -> None:
    plain = build_report(CTX, inputs())
    assert "notices" not in _sections(plain)["Export"][0]["run"]
    assert not any(i["kind"] == "scope_check" for i in _sections(plain)["Limits and unverified "
                                                                         "items"])


def test_low_closeness_on_every_claim_prints_the_banner_first() -> None:
    e6 = [{"claim_id": "CL-1", "label": "NONE_FOUND_IN_SCOPE", "closest_score": -9.0}]
    result = build_report(CTX, inputs(e6_details=e6, guards=GUARDS))
    md = render_markdown(result.report)
    assert md.splitlines()[2] == f"**{OUT_OF_SCOPE}**"
    limits = _sections(result)["Limits and unverified items"]
    assert any(i["kind"] == "scope_check" and i["out_of_scope"] for i in limits)


def test_one_close_claim_means_no_banner() -> None:
    e6 = [{"claim_id": "CL-1", "closest_score": -9.0}, {"claim_id": "CL-2", "closest_score": 1.0}]
    result = build_report(CTX, inputs(e6_details=e6, guards=GUARDS))
    assert OUT_OF_SCOPE not in render_markdown(result.report)


def test_an_irrelevant_fact_quote_is_hidden_and_listed_under_limits() -> None:
    e6 = [{"claim_id": "CL-1", "closest_score": 2.0}]
    result = build_report(CTX, inputs(e6_details=e6, guards=GUARDS, **_e7(-11.0)))
    feas = _sections(result)["Feasibility"]
    assert all(r["id"] != "i1" for dim in feas for r in dim["items"])
    assert "hidden by the scope guards" in feas[0]["rationale"]
    dropped = [i for i in _sections(result)["Limits and unverified items"]
               if i["kind"] == "dropped_fact"]
    assert dropped and dropped[0]["item_id"] == "i1"


def test_a_relevant_fact_quote_is_kept() -> None:
    e6 = [{"claim_id": "CL-1", "closest_score": 2.0}]
    result = build_report(CTX, inputs(e6_details=e6, guards=GUARDS, **_e7(1.5)))
    feas = _sections(result)["Feasibility"]
    assert any(r["id"] == "i1" and "source_quote" in r for dim in feas for r in dim["items"])


def test_the_label_is_printed_above_the_run_line() -> None:
    run = {"run_id": "R-1", "as_of": "2026-12-01", "snapshot_id": "S-1", "profile": "fast",
           "label": "UNREHEARSED RUN ON A NEW TOPIC SNAPSHOT"}
    md = render_markdown(build_report(CTX, inputs(run_info=run)).report)
    assert md.splitlines()[2] == "**UNREHEARSED RUN ON A NEW TOPIC SNAPSHOT**"


def test_query_plan_takes_e1_queries_then_facets_deduplicated_and_capped() -> None:
    from types import SimpleNamespace

    from engines.e2_corpus.idea_snapshot import MAX_QUERIES, plan_queries
    claims = [SimpleNamespace(facets=["microwave", "radiometry"], text="c1"),
              SimpleNamespace(facets=[], text="breast cancer screening")]
    e1 = SimpleNamespace(queries=["Microwave radiometry", "microwave  radiometry", "a", "b"],
                         profile=SimpleNamespace(claims=claims))
    out = plan_queries(e1)  # type: ignore[arg-type]
    # the duplicate E1 query is dropped; claim 1's facets equal it, so claim 2's text is added
    assert out == ["Microwave radiometry", "a", "b", "breast cancer screening"]
    assert len(out) <= MAX_QUERIES


def test_the_domain_banner_is_the_first_notice() -> None:
    run = {"run_id": "R-1", "as_of": "2026-12-01", "snapshot_id": "S-1", "profile": "fast",
           "banner": "Domain: Machine learning for cybersecurity (UNMEASURED: no gold rows, "
                     "no accuracy claim)", "label": "A LABEL"}
    e6 = [{"claim_id": "CL-1", "closest_score": -9.0}]
    result = build_report(CTX, inputs(run_info=run, e6_details=e6, guards=GUARDS))
    lines = render_markdown(result.report).splitlines()
    assert lines[2] == f"**{run['banner']}**"
    notices = [ln for ln in lines[:12] if ln.startswith("**") and ln.endswith("**")]
    assert notices[:3] == [f"**{run['banner']}**", "**A LABEL**", f"**{OUT_OF_SCOPE}**"]


def test_an_unmeasured_domain_replaces_the_evaluation_basis() -> None:
    from orchestration.routing import UNMEASURED_BASIS

    basis = {"unmeasured": True, "text": UNMEASURED_BASIS, "domain": "cybersecurity_ml"}
    limits = _sections(build_report(CTX, inputs(evaluation_basis=basis)))[
        "Limits and unverified items"]
    texts = [i["text"] for i in limits if i["kind"] == "evaluation_basis"]
    assert texts == [UNMEASURED_BASIS]
    assert not any("dev gold set" in i["text"] for i in limits)


def test_no_relevant_paper_fact_says_so() -> None:
    e6 = [{"claim_id": "CL-1", "closest_score": 2.0}]
    feas = _sections(build_report(CTX, inputs(e6_details=e6, guards=GUARDS,
                                              **_e7(-11.0))))["Feasibility"]
    assert "no relevant evidence in this corpus" in feas[0]["rationale"]
    kept = _sections(build_report(CTX, inputs(e6_details=e6, guards=GUARDS,
                                              **_e7(1.5))))["Feasibility"]
    assert "no relevant evidence in this corpus" not in kept[0]["rationale"]


def test_landscape_counts_say_what_they_count() -> None:
    land = {"papers_by_role": {"CLOSURE_CANDIDATE": 2003, "COMPETITOR": 27},
            "coverage": {"papers": 2030, "chunks": 10},
            "snapshot": {"snapshot_id": "S-1", "papers": 60}}
    md = render_markdown(build_report(CTX, inputs(landscape=land)).report)
    assert "'papers matched in this run (all roles)': 2030" in md
    assert "'papers in snapshot': 60" in md
