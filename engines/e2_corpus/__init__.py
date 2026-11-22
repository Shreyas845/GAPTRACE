"""E2 discovery and retrieval (stub over the scholarly mock).

Discovery returns only competitors and gap sources. Closure candidates are retrieved
separately, per frozen condition, after E5 freezes conditions (CLAUDE.md 2.1 rule 10).
"""

import hashlib
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from adapters.embedder import Embedder
from adapters.reranker import Reranker
from adapters.scholarly import ScholarlyPaper, ScholarlySource
from contracts import (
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
from contracts.ids import chunk_id, document_id, paper_id
from core.provenance import query_id
from engines.common import EngineContext

ENGINE = "e2_corpus"
VERSION = "0.1.0-stub"
CHUNKER_VERSION = "section-0.1"
PARSER = "fixture-text"
PARSER_VERSION = "0.1"
DISCOVERY_ROLES = {Role.GAP_SOURCE.value, Role.COMPETITOR.value}
TARGETED_MIN_OVERLAP = 0.3


@dataclass
class Corpus:
    papers: list[PaperRecord] = field(default_factory=list)
    sources: dict[str, ScholarlyPaper] = field(default_factory=dict)
    roles: list[PaperRole] = field(default_factory=list)
    documents: list[Document] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    hits: list[RetrievalHit] = field(default_factory=list)
    query_conditions: dict[str, str] = field(default_factory=dict)


def _paper_id(sp: ScholarlyPaper) -> str:
    year = sp.published_date.year if sp.published_date else None
    return paper_id(doi=sp.doi, arxiv_id=sp.arxiv_id, title=sp.title, year=year)


def _ingest(ctx: EngineContext, sp: ScholarlyPaper, scholarly: ScholarlySource,
            out: Corpus) -> None:
    pid = _paper_id(sp)
    prov = ctx.prov(ENGINE, VERSION)
    out.sources[pid] = sp
    out.papers.append(PaperRecord(
        paper_id=pid, doi=sp.doi, arxiv_id=sp.arxiv_id, openalex_id=sp.openalex_id,
        s2_id=sp.s2_id, title=sp.title, authors=sp.authors, venue=sp.venue,
        first_version_date=sp.first_version_date, published_date=sp.published_date,
        date_source=sp.date_source, oa_pdf_url=sp.oa_pdf_url, **prov))
    sections = scholarly.fetch_full_text(sp) or []
    full_text = "\n\n".join(s.text for s in sections)
    raw = full_text.encode("utf-8")
    did = document_id(raw)
    out.documents.append(Document(
        document_id=did, paper_id=pid, sha256=hashlib.sha256(raw).hexdigest(), parser=PARSER,
        parser_version=PARSER_VERSION,
        has_full_text=any(s.name.lower() != "abstract" for s in sections),
        parse_status="ok" if sections else "empty",
        warnings=["fixture text, not a parsed PDF"] if scholarly.is_mock else [], **prov))
    offset = 0
    for section in sections:
        start, end = offset, offset + len(section.text)
        out.chunks.append(Chunk(
            chunk_id=chunk_id(did, start, end, CHUNKER_VERSION), document_id=did, paper_id=pid,
            section=section.name, char_start=start, char_end=end, text=section.text,
            chunker_version=CHUNKER_VERSION, **prov))
        offset = end + 2


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def score_hits(ctx: EngineContext, query: str, qid: str, chunks: Sequence[Chunk], channel: str,
               embedder: Embedder, reranker: Reranker, limit: int) -> list[RetrievalHit]:
    if not chunks:
        return []
    query_vec, *chunk_vecs = embedder.embed([query, *(c.text for c in chunks)])
    rerank = reranker.score(query, [c.text for c in chunks])
    ranked = sorted(zip(chunks, chunk_vecs, rerank, strict=True), key=lambda t: -t[2])[:limit]
    prov = ctx.prov(ENGINE, VERSION)
    return [RetrievalHit(chunk_id=c.chunk_id, paper_id=c.paper_id, channel=channel,
                         dense=_cosine(query_vec, vec), rrf_rank=rank, rerank_score=score,
                         query_id=qid, **prov)
            for rank, (c, vec, score) in enumerate(ranked, start=1)]


def discover(ctx: EngineContext, idea: IdeaProfile, scholarly: ScholarlySource,
             embedder: Embedder, reranker: Reranker) -> Corpus:
    out = Corpus()
    domain = idea.domain_labels[0].label if idea.domain_labels else None
    found = scholarly.search(idea.text, until=ctx.as_of, domain=domain,
                             limit=ctx.profile.discovery_candidates_per_domain)
    for sp in found:
        if sp.role_hint not in DISCOVERY_ROLES:
            continue
        _ingest(ctx, sp, scholarly, out)
        out.roles.append(PaperRole(paper_id=out.papers[-1].paper_id, role=sp.role_hint,
                                   reason=f"discovery for domain {domain}",
                                   **ctx.prov(ENGINE, VERSION)))
    qid = query_id(ctx.run_id, 0, idea.text)
    out.hits = score_hits(ctx, idea.text, qid, out.chunks, "hybrid", embedder, reranker,
                          limit=len(out.chunks))
    return out


def retrieve_closure_candidates(
        ctx: EngineContext, round_: int, gaps: Sequence[GapObject],
        conditions: Sequence[ClosureCondition], known: dict[str, ScholarlyPaper],
        known_chunks: Iterable[Chunk], existing_roles: Iterable[PaperRole], domain: str | None,
        scholarly: ScholarlySource, embedder: Embedder, reranker: Reranker) -> Corpus:
    """Round 0 follows citations of each gap's source papers; later rounds are targeted
    searches on the gap statement. Only call this after the conditions are frozen."""
    if any(c.frozen_at is None for c in conditions):
        raise ValueError("closure-candidate retrieval requires frozen conditions")
    out = Corpus()
    chunks_by_paper: dict[str, list[Chunk]] = {}
    for c in known_chunks:
        chunks_by_paper.setdefault(c.paper_id, []).append(c)
    have_role: set[tuple[str, str]] = {(r.paper_id, r.role) for r in existing_roles}
    gaps_by_id = {g.gap_id: g for g in gaps}
    limit = ctx.profile.passages_per_condition

    for condition in conditions:
        gap = gaps_by_id[condition.gap_id]
        if round_ == 0:
            channel, query = "citation", condition.text
            candidates = [p for pid in gap.source_paper_ids if pid in known
                          for p in scholarly.citing_papers(known[pid].source_key,
                                                           until=ctx.as_of, limit=limit)]
        else:
            channel, query = "lexical", gap.statement
            candidates = scholarly.search(query, until=ctx.as_of, limit=limit, domain=domain,
                                          min_overlap=TARGETED_MIN_OVERLAP)
        candidate_ids = []
        for sp in candidates:
            pid = _paper_id(sp)
            if pid in gap.source_paper_ids:
                continue
            if pid not in known and pid not in out.sources:
                before = len(out.chunks)
                _ingest(ctx, sp, scholarly, out)
                chunks_by_paper[pid] = out.chunks[before:]
            if (pid, Role.CLOSURE_CANDIDATE.value) not in have_role:
                have_role.add((pid, Role.CLOSURE_CANDIDATE.value))
                out.roles.append(PaperRole(
                    paper_id=pid, role=Role.CLOSURE_CANDIDATE,
                    reason=f"{channel} retrieval for condition {condition.condition_id}, "
                           f"round {round_}", **ctx.prov(ENGINE, VERSION)))
            candidate_ids.append(pid)
        qid = query_id(ctx.run_id, round_, f"{condition.condition_id}|{query}")
        out.query_conditions[qid] = condition.condition_id
        passages = [c for pid in dict.fromkeys(candidate_ids) for c in chunks_by_paper.get(pid, [])]
        out.hits += score_hits(ctx, query, qid, passages, channel, embedder, reranker, limit)
    return out
