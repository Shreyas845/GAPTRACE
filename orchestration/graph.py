"""The workflow graph: the only place that decides which engine runs next.

E1 -> E2 discover -> E4 -> E5 form (gaps, frozen conditions) -> E2 closure retrieval
-> E4 -> E5 verify -> [any gap UNDETERMINED and fewer than 2 targeted rounds: back to
E2 closure retrieval] -> E3 -> (E6 || E7) -> E8.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langgraph.graph import END, START, StateGraph

from contracts import (
    Chunk,
    EvidenceRecord,
    GapObject,
    GapVerdict,
    IdeaProfile,
    PaperRecord,
    PaperRole,
    RetrievalHit,
)
from contracts.enums import GapStatus
from core.config.settings import get_settings
from core.llm import CallBudgetExhausted
from engines import (
    e1_idea,
    e2_corpus,
    e3_landscape,
    e6_align,
    e7_feasibility,
    e8_report,
)
from engines.common import EngineContext, assert_frozen_for_retrieval
from engines.e2_corpus.index import section_type
from engines.e2_corpus.retrieval import SnapshotRetriever
from engines.e3_landscape.snapshot import snapshot_landscape
from engines.e4_evidence.roles import (
    E4Stats,
    extract_competitor_evidence,
    extract_gap_candidates,
)
from engines.e5_verify import conditions as e5_conditions
from engines.e5_verify import formation as e5_formation
from engines.e5_verify import verify as e5_assess
from engines.e5_verify.formation import specificity as gap_specificity
from orchestration.deps import EngineDeps
from orchestration.state import RunState
from orchestration.verification import PoolBuildFailed

MAX_TARGETED_ROUNDS = 2


@dataclass
class E4Run:
    records: list[EvidenceRecord]
    chunks: dict[str, Chunk]
    stats: dict[str, Any]


_CITATION_MARKER = re.compile(r"\[\s*\d+(?:\s*[,;\u2013-]\s*\d+)*\s*\]")

def _role_papers(roles: Sequence[PaperRole], role: str, limit: int) -> list[str]:
    return list(dict.fromkeys(r.paper_id for r in roles if r.role == role))[:limit]


def run_e4(context: EngineContext, deps: EngineDeps, idea: IdeaProfile,
           roles: Sequence[PaperRole], papers: dict[str, PaperRecord],
           hits: Sequence[RetrievalHit], chunks: dict[str, Chunk]) -> E4Run:
    profile = deps.profile
    stats = E4Stats()
    records: list[EvidenceRecord] = []
    loaded: dict[str, Chunk] = {}
    claims = [{"claim_id": c.claim_id, "text": c.text} for c in idea.claims]
    budget_stop = None
    try:
        for pid in _role_papers(roles, "GAP_SOURCE", profile.e4_papers_per_role):
            paper_chunks = deps.retriever.paper_chunks(pid)
            loaded.update({c.chunk_id: c for c in paper_chunks})
            found, s = extract_gap_candidates(
                context, papers[pid], paper_chunks, deps.retriever.canonical_text, deps.llm,
                max_chunks=profile.e4_chunks_per_paper,
                max_items=profile.e4_candidates_per_paper,
                abstract_only=_abstract_only(paper_chunks))
            records += found
            stats.add(s)
        hit_order = {h.chunk_id: i for i, h in enumerate(hits)}
        for pid in _role_papers(roles, "COMPETITOR", profile.e4_papers_per_role):
            paper_chunks = deps.retriever.paper_chunks(pid)
            loaded.update({c.chunk_id: c for c in paper_chunks})
            ordered = sorted(paper_chunks, key=lambda c: (
                hit_order.get(c.chunk_id, len(hit_order)), c.char_start))
            found, s = extract_competitor_evidence(
                context, papers[pid], ordered, claims, deps.retriever.canonical_text, deps.llm,
                max_chunks=profile.e4_chunks_per_paper,
                abstract_only=_abstract_only(paper_chunks))
            records += found
            stats.add(s)
    except CallBudgetExhausted as exc:
        budget_stop = str(exc)
    summary = {**{k: getattr(stats, k) for k in ("papers", "llm_calls", "llm_failures",
                                                  "proposed", "verified",
                                                  "dropped_unverified", "stored")},
               "verification_rate": stats.verification_rate, "drop_rate": stats.drop_rate,
               "budget_stop": budget_stop, "failure_reasons": stats.failure_reasons[:5],
               "case_folded_ids": stats.case_folded_ids}
    new_chunks = {k: v for k, v in loaded.items() if k not in chunks}
    return E4Run(records, new_chunks, summary)


def _abstract_only(paper_chunks: Sequence[Chunk]) -> bool:
    return not any(section_type(c.section) not in {"abstract", "citation_context"}
                   for c in paper_chunks)


def latest_verdicts(verdicts: list[GapVerdict]) -> dict[str, GapVerdict]:
    latest: dict[str, GapVerdict] = {}
    for verdict in verdicts:
        latest[verdict.gap_id] = verdict
    return latest


def pending_gaps(state: RunState, round_: int) -> list[GapObject]:
    if round_ == 0:
        return list(state["gaps"])
    latest = latest_verdicts(state["verdicts"])
    return [g for g in state["gaps"] if g.gap_id in latest
            and latest[g.gap_id].status == GapStatus.UNDETERMINED.value]


def graph_passages(state: RunState, conditions: Sequence[Any], deps: EngineDeps,
                   exclude_papers: Sequence[str] = ()) -> tuple[dict[str, list[Any]], Any]:
    """Each condition's passages from this run's closure hits (query -> condition), best
    rerank first, `passages_per_condition` at most, and the coverage counts V4 reads."""
    from engines.e5_verify.rules import CoverageRecord
    from engines.e5_verify.verify import Passage

    k = deps.profile.passages_per_condition
    meta = getattr(deps.retriever, "papers", {})
    out: dict[str, list[Any]] = {}
    channels: set[str] = set()
    full_text: set[str] = set()
    for cond in conditions:
        qids = {q for q, c in state["query_conditions"].items() if c == cond.condition_id}
        hits = [h for h in state["hits"] if h.query_id in qids and h.chunk_id in state["chunks"]]
        hits.sort(key=lambda h: (-(h.rerank_score or 0.0), h.rrf_rank or 0, h.chunk_id))
        seen: set[str] = set()
        chosen = []
        for h in hits:
            if h.chunk_id in seen or h.paper_id in exclude_papers:  # V2: not the source
                continue
            seen.add(h.chunk_id)
            chunk = state["chunks"][h.chunk_id]
            doc = state["documents"].get(chunk.document_id)
            abstract_only = doc is None or not doc.has_full_text
            channels.add(h.channel)
            if not abstract_only:
                full_text.add(h.paper_id)
            chosen.append(Passage(chunk, state["papers"][h.paper_id], h.rerank_score or 0.0,
                                  abstract_only, getattr(meta.get(h.paper_id), "available", None),
                                  h.channel == "citation"))
            if len(chosen) >= k:
                break
        out[cond.condition_id] = chosen
    coverage = CoverageRecord(full_text_papers=len(full_text),
                              passages_per_condition={c: len(v) for c, v in out.items()},
                              sources_used=len(channels), affecting_skips=[])
    return out, coverage


def build_graph(deps: EngineDeps, *, until: str | None = None) -> Any:
    """The compiled workflow. `until="e5_form"` stops after gaps and frozen conditions
    (prebuild-pools uses it to know which pools a run of this idea needs)."""
    def ctx(state: RunState) -> EngineContext:
        run = state["run"]
        return EngineContext(run_id=run.run_id, as_of=run.as_of_date, is_mock=deps.is_mock,
                             profile=deps.profile, corpus_snapshot_id=run.corpus_snapshot_id,
                             clock=deps.clock)

    def idea_node(state: RunState) -> dict[str, Any]:
        result = e1_idea.formalize_idea(ctx(state), state["idea_text"], deps.llm)
        return {"idea": result.profile, "e1_queries": result.queries,
                "e1_method": result.method, "e1_failure": result.llm_failure,
                "records": [result.profile]}

    def discover_node(state: RunState) -> dict[str, Any]:
        found = e2_corpus.discover(ctx(state), state["idea"], deps.retriever,
                                   queries=state.get("e1_queries", []))
        return {
            "papers": found.papers, "roles": found.roles, "documents": found.documents,
            "chunks": found.chunks, "hits": found.hits, "evidence": {}, "extracted": set(),
            "query_conditions": {}, "assessments": [], "verdicts": [],
            "records": found.created,
        }

    def evidence_node(state: RunState) -> dict[str, Any]:
        """E4 with the LLM: GAP_SOURCE candidates and COMPETITOR evidence for the top papers
        of each role (fast profile: 8 papers, 12 chunks each)."""
        context = ctx(state)
        found = run_e4(context, deps, state["idea"], state["roles"], state["papers"],
                       state["hits"], state["chunks"])
        new = [e for e in found.records if e.evidence_id not in state["evidence"]]
        return {"evidence": {**state["evidence"], **{e.evidence_id: e for e in new}},
                "chunks": {**state["chunks"], **found.chunks}, "e4_stats": found.stats,
                "records": new}

    def closure_extract_node(state: RunState) -> dict[str, Any]:
        """Since Phase 4B the closure extraction runs inside E5 (one batched E4 call per
        condition over the passages it assesses); this step only keeps the graph's shape."""
        return {}

    def _source_text(paper_id: str) -> str:
        """The source paper's stored text (full text, else its abstract chunk), joined, with
        citation markers such as [1] or [3, 7-9] removed: otherwise any small number in a
        drafted condition ("epsilon <= 1") counted as grounded by a reference marker."""
        text = "\n".join(c.text for c in deps.retriever.paper_chunks(paper_id))
        return _CITATION_MARKER.sub(" ", text)

    def form_node(state: RunState) -> dict[str, Any]:
        """E5 Part A and B: gaps from verified GAP_SOURCE evidence, then conditions drafted,
        reviewed and frozen per eligible gap (at most `e5_max_gaps`). Only gaps with frozen
        conditions go on to closure retrieval; no status is assigned here."""
        context = ctx(state)
        evidence = state["evidence"]
        papers = state["papers"]
        retriever_papers = getattr(deps.retriever, "papers", {})
        dates = {pid: getattr(retriever_papers.get(pid), "available", None) for pid in papers}
        candidates = list(evidence.values())
        specificity: dict[str, Any] = {}
        if deps.idea_mode:  # idea-mode guard (c): generic survey sentences are not gaps
            gap_like = [(e.evidence_id, e.quote) for e in candidates
                        if e.evidence_type in e5_formation.GAP_TYPES]
            kept, rejected = gap_specificity.filter_texts(gap_like)
            # Idea-mode feature (f): each remaining candidate's quote scored against the idea
            # text with the run's cross-encoder, logged only. Dropping below the fact-relevance
            # threshold was tried on 18 Dec (R-01MA3JN4ZMDRD62BJSZGY5MGK0) and removed every
            # gap: that threshold was calibrated on passages, and single sentences score lower.
            # It stays a logged feature until a gap-level threshold is calibrated on probes.
            idea_text = state["idea"].text or ""
            relevance: dict[str, float] = {}
            if idea_text:
                for eid, quote in gap_like:
                    if eid not in kept:
                        continue
                    score = round(float(deps.reranker.score(idea_text, [quote])[0]), 4)
                    relevance[eid] = score
            drop = {r["id"] for r in rejected}
            candidates = [e for e in candidates if e.evidence_id not in drop]
            specificity = {"version": gap_specificity.VERSION, "candidates": len(gap_like),
                           "kept": len(kept), "rejected": rejected,
                           "topic_relevance": relevance,
                           "topic_min_relevance": get_settings().fact_min_relevance}
        all_gaps = e5_formation.form_gaps(context, candidates, papers,
                                          state["roles"], available_dates=dates)
        eligible = sorted((g for g in all_gaps if g.eligible),
                          key=lambda g: (-g.corroboration_count, g.gap_id))
        sets = []
        for gap in eligible[:deps.profile.e5_max_gaps]:
            quote = evidence[gap.evidence_ids[0]].quote if gap.evidence_ids else gap.statement
            title = papers[gap.source_paper_ids[0]].title if gap.source_paper_ids else ""
            # Idea-mode guard (b): V11 grounding, as on the evaluation path (gap_rows): a
            # number or name in a condition must occur in the gap quote or the source text.
            source_text = (_source_text(gap.source_paper_ids[0])
                           if deps.idea_mode and gap.source_paper_ids else None)
            sets.append(e5_conditions.form_conditions(context, gap, quote, title, deps.llm,
                                                      now=context.clock(),
                                                      source_text=source_text))
        frozen_ids = {s.gap_id for s in sets if s.outcome == "frozen"}
        conditions = [c for s in sets for c in s.frozen]
        return {"gaps": [g for g in all_gaps if g.gap_id in frozen_ids],
                "conditions": conditions, "condition_sets": sets,
                **({"gap_specificity": specificity} if specificity else {}),
                "records": [*all_gaps, *[c for s in sets for c in s.records]]}

    def closure_node(state: RunState) -> dict[str, Any]:
        round_ = state.get("closure_round", -1) + 1
        gaps = pending_gaps(state, round_)
        gap_ids = {g.gap_id for g in gaps}
        for gap in gaps:  # D4: never retrieve closure candidates for an unfrozen gap
            assert_frozen_for_retrieval(
                gap.gap_id, [c for c in state["conditions"] if c.gap_id == gap.gap_id])
        idea = state["idea"]
        found = e2_corpus.retrieve_closure_candidates(
            ctx(state), round_, gaps, [c for c in state["conditions"] if c.gap_id in gap_ids],
            state["roles"], idea.domain_labels[0].label if idea.domain_labels else None,
            deps.retriever)
        return {
            "closure_round": round_,
            "papers": {**state["papers"], **found.papers},
            "roles": [*state["roles"], *found.roles],
            "documents": {**state["documents"], **found.documents},
            "chunks": {**state["chunks"], **found.chunks},
            "hits": [*state["hits"], *found.hits],
            "query_conditions": {**state["query_conditions"], **found.query_conditions},
            "records": found.created,
        }

    def verify_node(state: RunState) -> dict[str, Any]:
        """E5 (Phase 4B): passages from this run's closure retrieval, features from the LLM
        and NLI, states and statuses from the rules. An incomplete assessment (budget or
        quota) gives no verdict and the gap leaves the retry loop (V10)."""
        context = ctx(state)
        round_ = state["closure_round"]
        assessments: list[Any] = []
        verdicts: list[Any] = []
        evidence: list[Any] = []
        incomplete = dict(state.get("incomplete_gaps", {}))
        for gap in pending_gaps(state, round_):
            if gap.gap_id in incomplete:
                continue
            conds = [c for c in state["conditions"] if c.gap_id == gap.gap_id]
            source = state["papers"].get(gap.source_paper_ids[0]) if gap.source_paper_ids \
                else None
            if deps.pools is not None:
                if source is None:
                    incomplete[gap.gap_id] = "no source paper: no closure pool"
                    continue
                try:
                    pooled = deps.pools.assess(context, gap, source, conds, deps.llm, deps.nli)
                except PoolBuildFailed as exc:
                    incomplete[gap.gap_id] = f"pool: {exc}"
                    continue
                result, rounds = pooled.assessment, pooled.rounds
                notes: dict[str, Any] = {"pool_id": pooled.pool_id,
                                         "coverage": pooled.coverage_counts}
            else:
                passages, coverage = graph_passages(state, conds, deps, gap.source_paper_ids)
                result = e5_assess.assess_gap(
                    context, gap, conds, passages, coverage, source.title if source else "",
                    deps.retriever.canonical_text, deps.llm, deps.nli, deps.profile.e5,
                    samples=3 if deps.profile.name == "full" else 1,
                    second_opinion_for_all=deps.profile.name == "full")
                rounds, notes = round_, {"coverage": coverage.__dict__}
            if result.incomplete:
                incomplete[gap.gap_id] = result.incomplete
                continue
            found, verdict = e5_assess.verdict_records(context, result, search_rounds=rounds,
                                                       notes=notes)
            assessments += found
            verdicts += [verdict] if verdict else []
            evidence += result.evidence
        new_evidence = [e for e in {x.evidence_id: x for x in evidence}.values()
                        if e.evidence_id not in state["evidence"]]
        return {"assessments": [*state["assessments"], *assessments],
                "verdicts": [*state["verdicts"], *verdicts],
                "evidence": {**state["evidence"], **{e.evidence_id: e for e in new_evidence}},
                "incomplete_gaps": incomplete,
                "records": [*new_evidence, *assessments, *verdicts]}

    def route_after_verify(state: RunState) -> str:
        latest = latest_verdicts(state["verdicts"])
        undetermined = any(v.status == GapStatus.UNDETERMINED.value for v in latest.values())
        # With gap pools the widening rounds (V8) already ran inside the pool assessment.
        if undetermined and deps.pools is None and state["closure_round"] < MAX_TARGETED_ROUNDS:
            return "e2_closure"
        return "e3_landscape"

    def landscape_node(state: RunState) -> dict[str, Any]:
        """E3: descriptive counts for this run's papers and, on a stored snapshot, for the
        whole snapshot. No scores (CLAUDE.md 2.1 rule 4)."""
        landscape = e3_landscape.describe(
            list(state["papers"].values()), state["roles"], list(state["documents"].values()),
            list(state["chunks"].values()))
        if isinstance(deps.retriever, SnapshotRetriever):
            landscape["snapshot"] = snapshot_landscape(deps.retriever.engine,
                                                       deps.retriever.snapshot_id)
        return {"landscape": landscape}

    def prior_art(state: RunState) -> e6_align.PriorArt:
        meta = getattr(deps.retriever, "papers", {})
        papers = state["papers"]
        full = {d.paper_id for d in state["documents"].values() if d.has_full_text}

        def available(pid: str) -> Any:
            if pid in meta and hasattr(meta[pid], "available"):
                return meta[pid].available
            paper = papers.get(pid)
            return paper and (paper.first_version_date or paper.published_date)

        return e6_align.PriorArt(chunks_of=deps.retriever.paper_chunks,
                                 text_of=deps.retriever.canonical_text,
                                 available_of=available, full_text_of=lambda p: p in full)

    def align_node(state: RunState) -> dict[str, Any]:
        """E6 (Addendum 6 B1): features from one private LLM call per claim, labels from
        engines/e6_align/rules.py."""
        evidence = state["evidence"]
        competitor = [e for e in evidence.values() if "claim=" in (e.rationale or "")]
        result = e6_align.assess_claims(
            ctx(state), state["idea"], state["gaps"], state["conditions"],
            list(latest_verdicts(state["verdicts"]).values()), state["papers"],
            state["roles"], competitor, evidence, prior_art(state), deps.llm, deps.nli,
            deps.reranker, deps.profile.e6, max_candidates=deps.profile.e4_papers_per_role)
        new = {e.evidence_id: e for e in result.evidence if e.evidence_id not in evidence}
        return {"claim_assessments": result.claims, "e6_evidence": new,
                "e6_details": result.details,
                "e6_stats": {"llm_calls": result.llm_calls, "failures": result.failures},
                "records": [*new.values(), *result.claims]}

    def _fact_relevance(state: RunState, details: dict[str, Any]) -> dict[str, float]:
        """Scope guard (b): each E7 quote source's passage (its chunk, else the quote) scored
        by the run's cross-encoder against every claim; the best claim's score is kept. E8
        hides a FACT whose source scores below `fact_min_relevance`. A feature, not a label."""
        # Idea-mode guard (e): relevance to the idea as well as to each claim.
        claims = [c.text for c in state["idea"].claims] + (
            [state["idea"].text] if deps.idea_mode and state["idea"].text else [])
        evidence = state["evidence"]
        texts: dict[str, dict[str, str]] = {}
        out: dict[str, float] = {}
        for alias, src in sorted(details.get("sources", {}).items()):
            ev = evidence.get(src["evidence_id"])
            passage = src["quote"]
            if ev is not None:
                if ev.paper_id not in texts:
                    texts[ev.paper_id] = {c.chunk_id: c.text
                                          for c in deps.retriever.paper_chunks(ev.paper_id)}
                passage = texts[ev.paper_id].get(ev.chunk_id, passage)
            if claims:
                out[alias] = round(max(deps.reranker.score(t, [passage])[0] for t in claims), 4)
        return out

    def feasibility_node(state: RunState) -> dict[str, Any]:
        """E7 (Addendum 6 B2): a capped private loop; labels from e7 rules."""
        measurements = deps.measure()
        result = e7_feasibility.assess_feasibility(
            ctx(state), state["idea"], list(state["evidence"].values()), measurements,
            deps.llm, deps.profile.e7,
            titles={pid: p.title for pid, p in state["papers"].items() if p.title})
        if deps.scope_guards or get_settings().scope_guards:
            result.details["fact_relevance"] = _fact_relevance(state, result.details)
        return {"feasibility": result.profiles, "e7_details": [result.details],
                "e7_stats": {"llm_calls": result.llm_calls, "failures": result.failures},
                "measurements": measurements, "records": result.profiles}

    def _guards() -> dict[str, float] | None:
        st = get_settings()
        return ({"min_closeness": st.scope_min_closeness,
                 "min_relevance": st.fact_min_relevance}
                if deps.scope_guards or st.scope_guards else None)

    def report_node(state: RunState) -> dict[str, Any]:
        """E8 (Addendum 6 B3): templated sections over the run's records; the checks decide
        whether the report may be exported."""
        run = state["run"]
        evidence = {**state["evidence"], **state.get("e6_evidence", {})}
        papers = dict(state["papers"])
        missing = {e.paper_id for e in evidence.values()} - papers.keys()
        if missing and deps.pools is not None:
            papers |= deps.pools.papers(missing)  # pool papers: titles for the quotes
        result = e8_report.build_report(ctx(state), e8_report.ReportInputs(
            records=state["records"], idea=state["idea"], landscape=state["landscape"],
            papers=papers, gaps=state["gaps"], conditions=state["conditions"],
            verdicts=list(latest_verdicts(state["verdicts"]).values()),
            assessments=state["assessments"], evidence=evidence,
            incomplete_gaps=state.get("incomplete_gaps", {}),
            claims=state["claim_assessments"], e6_details=state.get("e6_details", []),
            feasibility=state["feasibility"], e7_details=state.get("e7_details", []),
            evaluation_basis=deps.evaluation_basis or {},
            run_info={"run_id": run.run_id, "as_of": run.as_of_date,
                      "snapshot_id": run.corpus_snapshot_id, "profile": deps.profile.name,
                      **({"label": label}
                         if (label := deps.report_label or get_settings().report_label)
                         else {}),
                      **({"banner": deps.domain_banner} if deps.domain_banner else {})},
            guards=_guards()))
        return {"report": result.report, "export_allowed": result.export_allowed,
                "export_message": result.message, "records": [result.report]}

    graph = StateGraph(RunState)
    graph.add_node("e1_idea", idea_node)
    graph.add_node("e2_discover", discover_node)
    graph.add_node("e4_extract", evidence_node)
    graph.add_node("e5_form", form_node)
    graph.add_node("e2_closure", closure_node)
    graph.add_node("e4_closure", closure_extract_node)
    graph.add_node("e5_verify", verify_node)
    graph.add_node("e3_landscape", landscape_node)
    graph.add_node("e6_align", align_node)
    graph.add_node("e7_feasibility", feasibility_node)
    graph.add_node("e8_report", report_node)

    graph.add_edge(START, "e1_idea")
    graph.add_edge("e1_idea", "e2_discover")
    graph.add_edge("e2_discover", "e4_extract")
    graph.add_edge("e4_extract", "e5_form")
    if until == "e5_form":
        graph.add_edge("e5_form", END)
        return graph.compile()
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
