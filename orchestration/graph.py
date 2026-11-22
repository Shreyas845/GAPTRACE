"""The workflow graph: the only place that decides which engine runs next.

E1 -> E2 discover -> E4 -> E5 form (gaps, frozen conditions) -> E2 closure retrieval
-> E4 -> E5 verify -> [any gap UNDETERMINED and fewer than 2 targeted rounds: back to
E2 closure retrieval] -> E3 -> (E6 || E7) -> E8.
"""

from typing import Any

from langgraph.graph import END, START, StateGraph

from contracts import GapObject, GapVerdict
from contracts.enums import GapStatus
from engines import (
    e1_idea,
    e2_corpus,
    e3_landscape,
    e4_evidence,
    e5_verify,
    e6_align,
    e7_feasibility,
    e8_report,
)
from engines.common import EngineContext
from engines.e5_verify import conditions as e5_conditions
from engines.e5_verify import formation as e5_formation
from orchestration.deps import EngineDeps
from orchestration.state import RunState

MAX_TARGETED_ROUNDS = 2


def latest_verdicts(verdicts: list[GapVerdict]) -> dict[str, GapVerdict]:
    latest: dict[str, GapVerdict] = {}
    for verdict in verdicts:
        latest[verdict.gap_id] = verdict
    return latest


def pending_gaps(state: RunState, round_: int) -> list[GapObject]:
    if round_ == 0:
        return list(state["gaps"])
    latest = latest_verdicts(state["verdicts"])
    return [g for g in state["gaps"]
            if latest[g.gap_id].status == GapStatus.UNDETERMINED.value]


def build_graph(deps: EngineDeps) -> Any:
    def ctx(state: RunState) -> EngineContext:
        run = state["run"]
        return EngineContext(run_id=run.run_id, as_of=run.as_of_date, is_mock=deps.is_mock,
                             profile=deps.profile, corpus_snapshot_id=run.corpus_snapshot_id,
                             clock=deps.clock)

    def idea_node(state: RunState) -> dict[str, Any]:
        idea = e1_idea.formalize_idea(ctx(state), state["idea_text"], deps.llm)
        return {"idea": idea, "records": [idea]}

    def discover_node(state: RunState) -> dict[str, Any]:
        found = e2_corpus.discover(ctx(state), state["idea"], deps.scholarly, deps.embedder,
                                   deps.reranker)
        return {
            "sources": dict(found.sources), "papers": {p.paper_id: p for p in found.papers},
            "roles": found.roles, "documents": {d.document_id: d for d in found.documents},
            "chunks": {c.chunk_id: c for c in found.chunks}, "hits": found.hits,
            "evidence": {}, "extracted": set(), "query_conditions": {}, "assessments": [],
            "verdicts": [],
            "records": [*found.papers, *found.roles, *found.documents, *found.chunks,
                        *found.hits],
        }

    def extract_node(state: RunState) -> dict[str, Any]:
        evidence, done = e4_evidence.extract(ctx(state), state["chunks"].values(),
                                             state["roles"], state["documents"],
                                             state["extracted"])
        new = [e for e in evidence if e.evidence_id not in state["evidence"]]
        return {"evidence": {**state["evidence"], **{e.evidence_id: e for e in new}},
                "extracted": done, "records": new}

    def form_node(state: RunState) -> dict[str, Any]:
        context = ctx(state)
        gaps = e5_formation.form_gaps(context, list(state["evidence"].values()),
                                      state["papers"], state["roles"])
        conditions = e5_conditions.draft_and_freeze(context, gaps)
        return {"gaps": gaps, "conditions": conditions, "records": [*gaps, *conditions]}

    def closure_node(state: RunState) -> dict[str, Any]:
        round_ = state.get("closure_round", -1) + 1
        gaps = pending_gaps(state, round_)
        gap_ids = {g.gap_id for g in gaps}
        idea = state["idea"]
        found = e2_corpus.retrieve_closure_candidates(
            ctx(state), round_, gaps, [c for c in state["conditions"] if c.gap_id in gap_ids],
            state["sources"], state["chunks"].values(), state["roles"],
            idea.domain_labels[0].label if idea.domain_labels else None,
            deps.scholarly, deps.embedder, deps.reranker)
        return {
            "closure_round": round_,
            "sources": {**state["sources"], **found.sources},
            "papers": {**state["papers"], **{p.paper_id: p for p in found.papers}},
            "roles": [*state["roles"], *found.roles],
            "documents": {**state["documents"], **{d.document_id: d for d in found.documents}},
            "chunks": {**state["chunks"], **{c.chunk_id: c for c in found.chunks}},
            "hits": [*state["hits"], *found.hits],
            "query_conditions": {**state["query_conditions"], **found.query_conditions},
            "records": [*found.papers, *found.roles, *found.documents, *found.chunks,
                        *found.hits],
        }

    def verify_node(state: RunState) -> dict[str, Any]:
        round_ = state["closure_round"]
        assessments, verdicts = e5_verify.verify_gaps(
            ctx(state), round_, pending_gaps(state, round_), state["conditions"],
            list(state["evidence"].values()), state["hits"], state["query_conditions"],
            state["papers"], deps.nli)
        return {"assessments": [*state["assessments"], *assessments],
                "verdicts": [*state["verdicts"], *verdicts],
                "records": [*assessments, *verdicts]}

    def route_after_verify(state: RunState) -> str:
        latest = latest_verdicts(state["verdicts"])
        undetermined = any(v.status == GapStatus.UNDETERMINED.value for v in latest.values())
        if undetermined and state["closure_round"] < MAX_TARGETED_ROUNDS:
            return "e2_closure"
        return "e3_landscape"

    def landscape_node(state: RunState) -> dict[str, Any]:
        return {"landscape": e3_landscape.describe(
            list(state["papers"].values()), state["roles"], list(state["documents"].values()),
            list(state["chunks"].values()))}

    def align_node(state: RunState) -> dict[str, Any]:
        claims = e6_align.assess_claims(
            ctx(state), state["idea"], state["gaps"], state["conditions"],
            list(latest_verdicts(state["verdicts"]).values()), list(state["papers"].values()),
            state["roles"], deps.reranker)
        return {"claim_assessments": claims, "records": claims}

    def feasibility_node(state: RunState) -> dict[str, Any]:
        profiles = e7_feasibility.assess_feasibility(ctx(state), state["idea"])
        return {"feasibility": profiles, "records": profiles}

    def report_node(state: RunState) -> dict[str, Any]:
        result = e8_report.build_report(
            ctx(state), state["records"], state["gaps"], state["conditions"],
            list(latest_verdicts(state["verdicts"]).values()), state["evidence"],
            state["claim_assessments"], state["landscape"])
        return {"report": result.report, "export_allowed": result.export_allowed,
                "export_message": result.message, "records": [result.report]}

    graph = StateGraph(RunState)
    graph.add_node("e1_idea", idea_node)
    graph.add_node("e2_discover", discover_node)
    graph.add_node("e4_extract", extract_node)
    graph.add_node("e5_form", form_node)
    graph.add_node("e2_closure", closure_node)
    graph.add_node("e4_closure", extract_node)
    graph.add_node("e5_verify", verify_node)
    graph.add_node("e3_landscape", landscape_node)
    graph.add_node("e6_align", align_node)
    graph.add_node("e7_feasibility", feasibility_node)
    graph.add_node("e8_report", report_node)

    graph.add_edge(START, "e1_idea")
    graph.add_edge("e1_idea", "e2_discover")
    graph.add_edge("e2_discover", "e4_extract")
    graph.add_edge("e4_extract", "e5_form")
    graph.add_edge("e5_form", "e2_closure")
    graph.add_edge("e2_closure", "e4_closure")
    graph.add_edge("e4_closure", "e5_verify")
    graph.add_conditional_edges("e5_verify", route_after_verify,
                                ["e2_closure", "e3_landscape"])
    graph.add_edge("e3_landscape", "e6_align")
    graph.add_edge("e3_landscape", "e7_feasibility")
    graph.add_edge(["e6_align", "e7_feasibility"], "e8_report")
    graph.add_edge("e8_report", END)
    return graph.compile()
