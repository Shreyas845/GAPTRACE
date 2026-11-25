"""E2 discovery and retrieval over a Retriever (Phase 2 G).

discover(): each claim's text retrieves COMPETITOR candidates, and the claim text plus
GAP_QUERY_SUFFIX retrieves GAP_SOURCE candidates. retrieve_closure_candidates(): only after
E5 has frozen the conditions (CLAUDE.md 2.1 rule 10); round 0 follows citations of the
gap's source papers, later rounds are targeted hybrid searches on the gap statement.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from contracts import (
    BaseContract,
    Chunk,
    ClosureCondition,
    Document,
    GapObject,
    IdeaProfile,
    PaperRecord,
    PaperRole,
    RetrievalHit,
)
from contracts.enums import PaperRole as Role
from core.provenance import query_id
from engines.common import EngineContext
from engines.e2_corpus.retrieval import RetrievedSet, Retriever, SearchFilters

ENGINE = "e2_corpus"
VERSION = "0.2.0"
GAP_QUERY_SUFFIX = "limitations future work challenges unresolved"


@dataclass
class Corpus:
    papers: dict[str, PaperRecord] = field(default_factory=dict)
    documents: dict[str, Document] = field(default_factory=dict)
    chunks: dict[str, Chunk] = field(default_factory=dict)
    roles: list[PaperRole] = field(default_factory=list)
    hits: list[RetrievalHit] = field(default_factory=list)
    query_conditions: dict[str, str] = field(default_factory=dict)
    created: list[BaseContract] = field(default_factory=list)

    def absorb(self, found: RetrievedSet) -> None:
        self.papers.update(found.papers)
        self.documents.update(found.documents)
        self.chunks.update(found.chunks)
        self.hits += found.hits
        self.created += found.created


def _add_role(ctx: EngineContext, out: Corpus, have: set[tuple[str, str]], pid: str, role: Role,
              reason: str) -> None:
    if (pid, role.value) in have:
        return
    have.add((pid, role.value))
    record = PaperRole(paper_id=pid, role=role, reason=reason, **ctx.prov(ENGINE, VERSION))
    out.roles.append(record)
    out.created.append(record)


def _domain(idea: IdeaProfile) -> str | None:
    return idea.domain_labels[0].label if idea.domain_labels else None


def discover(ctx: EngineContext, idea: IdeaProfile, retriever: Retriever,
             queries: Sequence[str] = ()) -> Corpus:
    """Each claim's text and each E1 search query retrieve COMPETITOR candidates; each
    claim's text plus GAP_QUERY_SUFFIX retrieves GAP_SOURCE candidates."""
    out = Corpus()
    have: set[tuple[str, str]] = set()
    filters = SearchFilters(as_of=ctx.as_of, domain=_domain(idea))
    searches: list[tuple[Role, str, str]] = []
    for claim in idea.claims:
        searches += [(Role.COMPETITOR, claim.text, f"claim {claim.claim_id}"),
                     (Role.GAP_SOURCE, f"{claim.text} {GAP_QUERY_SUFFIX}",
                      f"claim {claim.claim_id}")]
    searches += [(Role.COMPETITOR, q, f"E1 query {q!r}") for q in queries]
    for role, query, origin in searches:
        found = retriever.search(ctx, query, filters)
        out.absorb(found)
        for rank, pid in enumerate(dict.fromkeys(h.paper_id for h in found.hits), start=1):
            _add_role(ctx, out, have, pid, role, f"retrieved for {origin} at paper rank {rank}")
    return out


def retrieve_closure_candidates(
        ctx: EngineContext, round_: int, gaps: Sequence[GapObject],
        conditions: Sequence[ClosureCondition], existing_roles: Iterable[PaperRole],
        domain: str | None, retriever: Retriever) -> Corpus:
    if any(c.frozen_at is None for c in conditions):
        raise ValueError("closure-candidate retrieval requires frozen conditions")
    out = Corpus()
    have: set[tuple[str, str]] = {(r.paper_id, r.role) for r in existing_roles}
    gaps_by_id = {g.gap_id: g for g in gaps}
    limit = ctx.profile.passages_per_condition
    for condition in conditions:
        gap = gaps_by_id[condition.gap_id]
        if round_ == 0:
            qid = query_id(ctx.run_id, round_, f"{condition.condition_id}|citing")
            candidate_chunks: list[Chunk] = []
            for source in gap.source_paper_ids:
                cited = retriever.citing(ctx, source, ctx.as_of)
                out.absorb(cited)
                for citer in cited.citers:
                    pid = citer.paper.paper_id
                    _add_role(ctx, out, have, pid, Role.CLOSURE_CANDIDATE,
                              f"cites gap source {source} (condition {condition.condition_id}, "
                              f"round {round_})")
                    candidate_chunks += [c for c in cited.chunks.values() if c.paper_id == pid]
            prov = ctx.prov(ENGINE, VERSION)
            hits = [RetrievalHit(chunk_id=c.chunk_id, paper_id=c.paper_id, channel="citation",
                                 rrf_rank=rank, query_id=qid, **prov)
                    for rank, c in enumerate(candidate_chunks[:limit], start=1)]
            out.hits += hits
            out.created += hits
        else:
            qid_key = f"{condition.condition_id}|targeted"
            qid = query_id(ctx.run_id, round_, qid_key)
            found = retriever.search(
                ctx, gap.statement,
                SearchFilters(as_of=ctx.as_of, domain=domain,
                              exclude_paper_ids=frozenset(gap.source_paper_ids),
                              min_rerank_score=retriever.targeted_min_score),
                round_=round_, top_k=limit, query_key=qid_key)
            out.absorb(found)
            for pid in dict.fromkeys(h.paper_id for h in found.hits):
                _add_role(ctx, out, have, pid, Role.CLOSURE_CANDIDATE,
                          f"targeted search for condition {condition.condition_id}, "
                          f"round {round_}")
        out.query_conditions[qid] = condition.condition_id
    return out
