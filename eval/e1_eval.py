"""F3: E1 evaluation on the dev ideas (never data/gold/test).

For each idea, E1 (LLM, private routing) and the rule baseline each produce search queries.
Each query runs through E2 hybrid search on the snapshot of the idea's gold domain; the
anticipating paper is "found" when it is among the first K distinct papers of any query.
The raw idea text as one query is reported as a reference point.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from core.llm import LLMClient
from engines.common import EngineContext
from engines.e1_idea import E1Result, baseline_formalize, formalize_idea
from engines.e2_corpus.retrieval import Retriever, SearchFilters
from eval.gold_loaders import IdeaRow

TOP_PAPERS = 20
CHUNKS_PER_QUERY = 100  # enough reranked chunks to see 20 distinct papers


@dataclass
class QuerySetResult:
    queries: list[str]
    best_rank: int | None = None
    best_query: str | None = None
    per_query_rank: list[int | None] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return self.best_rank is not None


@dataclass
class IdeaEval:
    idea_id: str
    domain: str
    anticipating: str | None
    status: str  # evaluated | no_anticipating_paper | not_in_snapshot | no_snapshot
    e1: E1Result | None = None
    spans_exact: tuple[int, int] = (0, 0)
    llm: QuerySetResult | None = None
    baseline: QuerySetResult | None = None
    idea_text: QuerySetResult | None = None
    snapshot_id: str | None = None


def paper_rank(retriever: Retriever, ctx: EngineContext, query: str, filters: SearchFilters,
               target: str, k: int = TOP_PAPERS) -> int | None:
    found = retriever.search(ctx, query, filters, top_k=CHUNKS_PER_QUERY)
    papers = list(dict.fromkeys(h.paper_id for h in found.hits))[:k]
    return papers.index(target) + 1 if target in papers else None


def run_queries(retriever: Retriever, ctx: EngineContext, queries: Sequence[str],
                filters: SearchFilters, target: str) -> QuerySetResult:
    out = QuerySetResult(list(queries))
    for q in queries:
        rank = paper_rank(retriever, ctx, q, filters, target)
        out.per_query_rank.append(rank)
        if rank is not None and (out.best_rank is None or rank < out.best_rank):
            out.best_rank, out.best_query = rank, q
    return out


def spans_exact(result: E1Result) -> tuple[int, int]:
    """(claims whose stored span equals the idea text at its offsets, claims)."""
    profile = result.profile
    spans = (profile.constraints or {}).get("e1", {}).get("claim_spans", {})
    ok = 0
    for claim in profile.claims:
        span = spans.get(claim.claim_id)
        ok += int(bool(span) and span[1] > span[0]
                  and 0 <= span[0] and span[1] <= len(profile.text))
    return ok, len(profile.claims)


def evaluate_idea(idea: IdeaRow, *, retriever: Retriever | None, snapshot_id: str | None,
                  resolve: Callable[[str, IdeaRow], str | None], ctx: EngineContext,
                  llm: LLMClient | None) -> IdeaEval:
    out = IdeaEval(idea.idea_id, idea.domain,
                   str(idea.anticipating_paper) if idea.anticipating_paper else None,
                   "evaluated", snapshot_id=snapshot_id)
    out.e1 = formalize_idea(ctx, idea.idea_text, llm)
    out.spans_exact = spans_exact(out.e1)
    baseline = baseline_formalize(ctx, idea.idea_text, reason="comparison baseline")
    if idea.anticipating_paper is None:
        out.status = "no_anticipating_paper"
        return out
    if retriever is None or snapshot_id is None:
        out.status = "no_snapshot"
        return out
    target = resolve(snapshot_id, idea)
    if target is None:
        out.status = "not_in_snapshot"
        return out
    filters = SearchFilters(as_of=ctx.as_of, domain=None)
    out.llm = run_queries(retriever, ctx, out.e1.queries, filters, target) \
        if out.e1.method == "llm" else None
    out.baseline = run_queries(retriever, ctx, baseline.queries, filters, target)
    out.idea_text = run_queries(retriever, ctx, [idea.idea_text], filters, target)
    return out


def summarize(results: Sequence[IdeaEval]) -> dict[str, Any]:
    done = [r for r in results if r.status == "evaluated"]

    def found(name: str) -> str:
        sets = [getattr(r, name) for r in done if getattr(r, name) is not None]
        return f"{sum(s.found for s in sets)}/{len(sets)}"

    return {"ideas": len(results), "evaluated": len(done),
            "e1_method_counts": {m: sum(r.e1 is not None and r.e1.method == m for r in results)
                                 for m in ("llm", "rule_baseline")},
            "found_in_top20": {"e1_llm_queries": found("llm"),
                               "baseline_queries": found("baseline"),
                               "idea_text_query": found("idea_text")},
            "status_counts": {s: sum(r.status == s for r in results)
                              for s in sorted({r.status for r in results})}}
