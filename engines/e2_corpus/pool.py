"""Closure-candidate pool per gap (Addendum 4 D6; Phase 4A Part C).

For one gap with FROZEN conditions and a maximum as_of, candidates come only from the window
(source available_date, as_of]:
  (a) OpenAlex citers of the source paper, oldest first;
  (b) per-condition keyword searches on OpenAlex and arXiv restricted to the window;
  (c) Semantic Scholar only when it works (it needs a key; unauthenticated calls are
      throttled, so without one it is skipped and the skip is recorded).
Candidates are deduplicated, dated with the D2 resolver, kept only when their available_date
is inside the window, and ranked by the cross-encoder on title + abstract against each
condition (the best condition's score counts). The top `pool_size` (fast 30, full 100) are
selected: open-access PDFs are fetched, parsed, chunked and embedded; papers without usable
full text get one abstract-only chunk. A coverage record states what was searched, found,
skipped and failed.

Gold answers never enter: this module reads no gold file, and the closing paper is in a pool
only if these searches find it (D1). One pool is built per gap at the latest as_of needed;
an earlier as_of filters the same pool by available_date (`pool_papers_as_of`).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from sqlalchemy import Engine, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from adapters.http_client import HttpError
from adapters.reranker import Reranker
from adapters.scholarly import ScholarlyPaper
from adapters.scholarly.arxiv import keyword_query
from contracts import Chunk, ClosureCondition, Document, GapObject, PaperRecord
from contracts.ids import chunk_id, document_id
from core.db import repository
from core.db.models import (
    DocumentParseRow,
    DocumentTextRow,
    GapPoolPaperRow,
    GapPoolRow,
)
from core.provenance import utc_now
from engines.common import assert_frozen_for_retrieval
from engines.e2_corpus.build import (
    BuildServices,
    BuildState,
    _prov,
    _Selection,
    embed_chunks,
    fetch_and_parse,
    provider_hosts,
    store_papers,
)
from engines.e2_corpus.chunking import CHUNKER_VERSION
from engines.e2_corpus.date_store import load_available_dates, resolve_dates
from engines.e2_corpus.dates import RESOLVER_VERSION
from engines.e2_corpus.dedup import CanonicalPaper, dedup
from engines.e2_corpus.parse import PARSER_VERSION

POOL_VERSION = "pool-1"
ABSTRACT_PARSER = "abstract-only"
ABSTRACT_PARSER_VERSION = "abstract-only-1"
# Provider publication dates can be a venue date long after the arXiv version, so provider
# date filters reach this far past as_of; the D2 available_date then decides membership.
DATE_SLACK = timedelta(days=365)
OPENALEX_PAGE = 200


@dataclass(frozen=True)
class PoolRequest:
    gap: GapObject
    conditions: Sequence[ClosureCondition]
    source: PaperRecord
    source_available: date
    as_of: date


@dataclass
class PoolResult:
    pool_id: str
    gap_id: str
    as_of_max: date
    coverage: dict[str, Any]
    papers: list[dict[str, Any]] = field(default_factory=list)
    reused: bool = False


def pool_id_for(gap_id: str, as_of: date, profile: str, condition_ids: Sequence[str]) -> str:
    key = json.dumps([gap_id, as_of.isoformat(), profile, sorted(condition_ids), POOL_VERSION,
                      RESOLVER_VERSION])
    return "GP-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def search_terms(condition_text: str) -> str:
    """OpenAlex keyword search words for a condition (the arXiv query's words)."""
    return " ".join(part.removeprefix("all:") for part in
                    keyword_query(condition_text).split(" AND ") if part)


def expected_calls(svc: BuildServices, n_conditions: int,
                   has_openalex_id: bool) -> dict[str, int]:
    """Upper bounds printed before a real pool build (Addendum 4 D7)."""
    prof = svc.profile
    citer_pages = math.ceil(prof.pool_citers_limit / OPENALEX_PAGE) if has_openalex_id else 0
    search_pages = n_conditions * math.ceil(prof.pool_search_limit / OPENALEX_PAGE)
    s2 = n_conditions if bool(svc.s2.headers) else 0
    candidates = prof.pool_citers_limit + n_conditions * 2 * prof.pool_search_limit
    return {"openalex": citer_pages + search_pages,
            "arxiv": n_conditions + math.ceil(candidates / 50),
            "semantic_scholar": s2, "pdf_downloads_max": prof.pool_size, "llm": 0}


def _collect(svc: BuildServices, req: PoolRequest, st: BuildState, start: date,
             end: date) -> tuple[list[tuple[ScholarlyPaper, str]], list[dict[str, Any]],
                                 list[str]]:
    prof = svc.profile
    provider_end = min(end + DATE_SLACK, svc.today)
    found: list[tuple[ScholarlyPaper, str]] = []
    queries: list[dict[str, Any]] = []
    skips: list[str] = []

    def run(label: str, provider: str, query: str, fetch: Any) -> None:
        if not st.allowed(provider):
            queries.append({"source": label, "query": query, "status": "skipped"})
            return
        try:
            papers = fetch()
        except HttpError as exc:
            st.failed(provider, exc, stage="pool", query=query)
            queries.append({"source": label, "query": query, "status": f"error {exc.status}"})
            return
        st.ok(provider)
        found.extend((p, label) for p in papers)
        queries.append({"source": label, "query": query, "status": "ok", "found": len(papers)})

    if req.source.openalex_id:
        oid = req.source.openalex_id
        run("openalex_citers", "openalex", f"cites:{oid} (ascending by date)",
            lambda: svc.openalex.citing_in_window(oid, start=start, end=provider_end,
                                                  limit=prof.pool_citers_limit))
    else:
        skips.append("openalex_citers: the source paper has no OpenAlex ID")
    for cond in req.conditions:
        terms = search_terms(cond.text)
        run(f"openalex_search:{cond.condition_id}", "openalex", terms,
            lambda t=terms: svc.openalex.search_in_window(
                t, start=start, end=provider_end, limit=prof.pool_search_limit))
        if svc.arxiv is None:
            skips.append("arxiv_search: no arXiv client")
        else:
            arxiv = svc.arxiv
            q = keyword_query(cond.text)
            run(f"arxiv_search:{cond.condition_id}", "arxiv", q,
                lambda q=q, a=arxiv: a.search(q, start=start, end=end,
                                              limit=prof.pool_search_limit))
    if bool(svc.s2.headers):
        for cond in req.conditions:
            terms = search_terms(cond.text)
            run(f"semantic_scholar_search:{cond.condition_id}", "semantic_scholar", terms,
                lambda t=terms: svc.s2.search(t, limit=prof.pool_search_limit))
    else:
        skips.append("semantic_scholar: skipped (no API key; unauthenticated requests are "
                     "throttled with HTTP 429, so it does not work here)")
    return found, queries, skips


def _abstract_chunk(svc: BuildServices, paper: CanonicalPaper) -> str | None:
    """One abstract-only document and chunk for a paper without usable full text."""
    if not paper.abstract:
        return None
    text = f"{paper.title}\n\n{paper.abstract}"
    did = document_id(f"{ABSTRACT_PARSER}\n{paper.paper_id}\n{text}".encode())
    prov = _prov(svc)
    with Session(svc.engine) as session, session.begin():
        repository.insert(session, Document(
            document_id=did, paper_id=paper.paper_id,
            sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(), parser=ABSTRACT_PARSER,
            parser_version=ABSTRACT_PARSER_VERSION, has_full_text=False, parse_status="ok",
            warnings=["abstract_only"], **prov))
        session.execute(pg_insert(DocumentParseRow).values(
            document_id=did, parser_version=ABSTRACT_PARSER_VERSION, parser=ABSTRACT_PARSER,
            parse_status="ok", has_full_text=False, warnings=["abstract_only"], **prov
        ).on_conflict_do_nothing())
        session.execute(pg_insert(DocumentTextRow).values(
            document_id=did, text=text, char_count=len(text), page_count=0,
            spans=[[0, len(text), None, "abstract", "body"]], parser=ABSTRACT_PARSER,
            parser_version=ABSTRACT_PARSER_VERSION, **prov).on_conflict_do_nothing())
        repository.insert_many(session, [Chunk(
            chunk_id=chunk_id(did, 0, len(text), CHUNKER_VERSION), document_id=did,
            paper_id=paper.paper_id, section="abstract", page_start=None, page_end=None,
            char_start=0, char_end=len(text), text=text, chunker_version=CHUNKER_VERSION,
            **prov)], extra_values={"parser_version": ABSTRACT_PARSER_VERSION})
    return did


def _stored(engine: Engine, pool_id: str) -> PoolResult | None:
    with Session(engine) as session:
        row = session.get(GapPoolRow, pool_id)
        if row is None:
            return None
        papers = session.scalars(select(GapPoolPaperRow).where(
            GapPoolPaperRow.pool_id == pool_id)).all()
        return PoolResult(row.pool_id, row.gap_id, row.as_of_max, dict(row.coverage),
                          [_paper_dict(p) for p in papers], reused=True)


def _paper_dict(p: GapPoolPaperRow) -> dict[str, Any]:
    return {"paper_id": p.paper_id, "sources": list(p.sources), "rank": p.rank,
            "score": p.score, "selected": p.selected, "available_date": p.available_date,
            "date_suspect": p.date_suspect, "abstract_only": p.abstract_only,
            "document_id": p.document_id}


def build_gap_pool(svc: BuildServices, reranker: Reranker, req: PoolRequest) -> PoolResult:
    assert_frozen_for_retrieval(req.gap.gap_id, req.conditions)  # D4, before any search
    frozen_ids = [c.condition_id for c in req.conditions]
    pid = pool_id_for(req.gap.gap_id, req.as_of, svc.profile.name, frozen_ids)
    if (stored := _stored(svc.engine, pid)) is not None:
        return stored
    start, end = req.source_available + timedelta(days=1), req.as_of
    if end < start:
        raise ValueError(f"as_of {end} is not after the source available_date "
                         f"{req.source_available}")
    st = BuildState(echo=svc.echo, http=svc.http, hosts=provider_hosts(svc))
    found, queries, skips = _collect(svc, req, st, start, end)
    per_source = Counter(label.split(":")[0] for _, label in found)
    canon = [c for c in dedup([p for p, _ in found]) if c.paper_id != req.source.paper_id]
    label_of = {p.source_key: label for p, label in found}
    sources = {c.paper_id: sorted({label_of[r.source_key].split(":")[0] for r in c.records
                                   if r.source_key in label_of}) for c in canon}

    store_papers(svc, [_Selection(c, False, None) for c in canon])
    dates_report = resolve_dates(svc.engine, [c.paper_id for c in canon], svc.arxiv,
                                 today=svc.today, run_id=svc.run_id)
    dates = load_available_dates(svc.engine, [c.paper_id for c in canon])
    in_window: list[CanonicalPaper] = []
    skipped: Counter[str] = Counter()
    for c in canon:
        available, suspect = dates.get(c.paper_id, (None, False))
        if available is None:
            skipped["undated"] += 1
        elif suspect:
            skipped["date_suspect"] += 1
        elif not start <= available <= end:
            skipped["outside_window"] += 1
        else:
            in_window.append(c)

    scores: dict[str, float] = {}
    if in_window:
        texts = [f"{c.title}. {c.abstract or ''}".strip() for c in in_window]
        best = [-math.inf] * len(in_window)
        for cond in req.conditions:
            for i, s in enumerate(reranker.score(cond.text, texts)):
                best[i] = max(best[i], float(s))
        scores = {c.paper_id: best[i] for i, c in enumerate(in_window)}
    ranked = sorted(in_window, key=lambda c: (-scores[c.paper_id], c.paper_id))
    selected = ranked[:svc.profile.pool_size]

    fetch_and_parse(svc, [_Selection(c, False, None) for c in selected], st)
    with Session(svc.engine) as session:
        ok = set(session.scalars(select(DocumentParseRow.document_id).where(
            DocumentParseRow.document_id.in_(list(st.documents.values())),
            DocumentParseRow.parser_version == PARSER_VERSION,
            DocumentParseRow.parse_status == "ok")))
    documents: dict[str, tuple[str | None, bool | None]] = {}
    for c in selected:
        did = st.documents.get(c.paper_id)
        if did in ok:
            documents[c.paper_id] = (did, False)
        else:  # no usable full text: an abstract-only chunk, or no text at all
            abstract_doc = _abstract_chunk(svc, c)
            documents[c.paper_id] = (abstract_doc, True if abstract_doc else None)
    doc_ids = [d for d, _ in documents.values() if d]
    embedded = embed_chunks(svc, doc_ids)

    selected_ids = {c.paper_id for c in selected}
    full_text = sum(1 for d, a in documents.values() if d and not a)
    abstract_only = sum(1 for d, a in documents.values() if d and a)
    with_oa = sum(1 for c in selected if c.oa_locations or c.arxiv_id)
    coverage: dict[str, Any] = {
        "pool_version": POOL_VERSION, "date_resolver_version": RESOLVER_VERSION,
        "window": {"start_exclusive": req.source_available.isoformat(),
                   "end_inclusive": end.isoformat()},
        "provider_date_filter_end": min(end + DATE_SLACK, svc.today).isoformat(),
        "candidates_per_source": dict(sorted(per_source.items())),
        "candidates_after_dedup": len(canon), "in_window": len(in_window),
        "skipped": dict(sorted(skipped.items())), "selected": len(selected),
        "cap": svc.profile.pool_size,
        "oa_share_selected": round(with_oa / len(selected), 4) if selected else None,
        "parsed_full_text": full_text, "abstract_only": abstract_only,
        "no_text": sum(1 for d, _ in documents.values() if d is None),
        "chunks_embedded_now": embedded, "queries": queries, "source_skips": skips,
        "errors": st.provider_failures, "providers_disabled_after_429": sorted(st.disabled),
        "pdf_failures": len(st.pdf_failures), "quarantined": len(st.quarantine),
        "dates": dates_report["counts"],
    }
    rank_of = {c.paper_id: i for i, c in enumerate(ranked, start=1)}
    paper_rows = []
    for c in canon:
        available, suspect = dates.get(c.paper_id, (None, False))
        did, abstract = documents.get(c.paper_id, (None, None))
        paper_rows.append({"pool_id": pid, "paper_id": c.paper_id,
                           "sources": sources.get(c.paper_id, []),
                           "rank": rank_of.get(c.paper_id),
                           "score": scores.get(c.paper_id),
                           "selected": c.paper_id in selected_ids, "available_date": available,
                           "date_suspect": suspect, "abstract_only": abstract,
                           "document_id": did})
    with Session(svc.engine) as session, session.begin():
        session.execute(pg_insert(GapPoolRow).values(
            pool_id=pid, gap_id=req.gap.gap_id, as_of_max=end,
            window_start=req.source_available, profile=svc.profile.name,
            condition_ids=frozen_ids, coverage=json.loads(json.dumps(coverage, default=str)),
            chunker_version=CHUNKER_VERSION, date_resolver_version=RESOLVER_VERSION,
            created_at=utc_now(), run_id=svc.run_id, is_mock=svc.is_mock
        ).on_conflict_do_nothing())
        for i in range(0, len(paper_rows), 500):
            session.execute(pg_insert(GapPoolPaperRow).values(paper_rows[i:i + 500])
                            .on_conflict_do_nothing())
    return PoolResult(pid, req.gap.gap_id, end, coverage, paper_rows)


def pool_papers_as_of(engine: Engine, pool_id: str, as_of: date) -> list[dict[str, Any]]:
    """The selected papers of a pool that were available at `as_of` (an earlier as_of reuses
    the pool built at the latest one)."""
    stored = _stored(engine, pool_id)
    if stored is None:
        raise KeyError(pool_id)
    return [p for p in stored.papers if p["selected"] and p["available_date"]
            and p["available_date"] <= as_of]
