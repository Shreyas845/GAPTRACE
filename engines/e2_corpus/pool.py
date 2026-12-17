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
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Literal

from sqlalchemy import Connection, Engine, bindparam, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from adapters.http_client import HttpError
from adapters.reranker import Reranker
from adapters.scholarly import ScholarlyPaper
from adapters.scholarly.ids import normalize_title
from contracts import Chunk, ClosureCondition, Document, GapObject, PaperRecord
from contracts.ids import chunk_id, document_id
from core.db import repository
from core.db.models import (
    ChunkRow,
    DocumentParseRow,
    DocumentTextRow,
    GapPoolPaperRow,
    GapPoolRow,
    PoolRankingRow,
)
from core.logging import get_logger, log_event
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
from engines.e2_corpus.dedup import CanonicalPaper, dedup, has_paper_id
from engines.e2_corpus.parse import PARSER_VERSION

POOL_VERSION = "pool-2"  # pool-1 + key-term queries, citer search, source records (D-138)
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
    size: int | None = None  # V8: a widened pool selects more ranked candidates


@dataclass
class PoolResult:
    pool_id: str
    gap_id: str
    as_of_max: date
    coverage: dict[str, Any]
    papers: list[dict[str, Any]] = field(default_factory=list)
    reused: bool = False


def pool_id_for(gap_id: str, as_of: date, profile: str, condition_ids: Sequence[str],
                size: int | None = None) -> str:
    parts: list[Any] = [gap_id, as_of.isoformat(), profile, sorted(condition_ids),
                        POOL_VERSION, RESOLVER_VERSION]
    if size is not None:
        parts.append(size)
    key = json.dumps(parts)
    return "GP-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


_TERM = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]{1,}")
_QUALIFIER = re.compile(r"\b(?:\d+(?:\.\d+)?[A-Za-z]*(?:-[a-z]+)?|[A-Z][A-Za-z0-9]*[A-Z0-9]"
                        r"[A-Za-z0-9\-]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)")
# Words that say what kind of evidence a condition wants, not what it is about.
GENERIC = frozenset("""
a an the of to and or in on for with by from at as is are be its it this that their than then
into using use used where when which while only also both each such without within between
reports report reported shows show showing compares compare compared provides provide measures
measure measured results result performance model models method methods baseline baselines
standard original same study paper published later evaluate evaluated evaluation successful
matches match matching level levels setting settings approach approaches significant
""".split())
MAX_TERMS_PER_QUERY = 3
MAX_QUERIES_PER_CONDITION = 3


def key_terms(text: str) -> list[str]:
    """A condition's specific terms: qualifiers (numbers with units, acronyms, CamelCase
    names) in text order, then the other non-generic words, longest first."""
    qualifiers = [q.lower() for q in _QUALIFIER.findall(text)]
    words = [w.lower() for w in _TERM.findall(text)]
    rest = sorted((w for w in dict.fromkeys(words) if w not in GENERIC and len(w) > 2
                   and w not in qualifiers), key=lambda w: (-len(w), words.index(w)))
    return [t for t in dict.fromkeys(qualifiers + rest) if t not in GENERIC]


def condition_queries(text: str) -> list[list[str]]:
    """At most 3 queries of 2-3 key terms each (D-138): the most specific terms together,
    then the lead term with the next ones, then the second term with the rest. A condition
    with one key term gives one one-term query."""
    t = key_terms(text)
    if len(t) <= 1:
        return [t] if t else []
    groups = [t[0:3], [t[0], *t[3:5]], [t[1], *t[5:7]]]
    out: list[list[str]] = []
    for g in groups:
        if len(g) >= 2 and g not in out:
            out.append(g[:MAX_TERMS_PER_QUERY])
    return out[:MAX_QUERIES_PER_CONDITION]


def arxiv_query(terms: Sequence[str]) -> str:
    return " AND ".join(f"all:{t}" for t in terms)


def expected_calls(svc: BuildServices, n_queries: int, n_source_records: int) -> dict[str, int]:
    """Upper bounds printed before a real pool build (Addendum 4 D7)."""
    prof = svc.profile
    ascending = math.ceil(prof.pool_citers_limit / OPENALEX_PAGE) if n_source_records else 0
    per_query = math.ceil(prof.pool_citer_search_limit / OPENALEX_PAGE) if n_source_records \
        else 0
    search_pages = n_queries * math.ceil(prof.pool_search_limit / OPENALEX_PAGE)
    candidates = prof.pool_citers_limit + n_queries * (prof.pool_citer_search_limit
                                                       + 2 * prof.pool_search_limit)
    return {"openalex": 4 + ascending + n_queries * per_query + search_pages,
            "arxiv": n_queries + math.ceil(candidates / 50),
            "semantic_scholar": n_queries if bool(svc.s2.headers) else 0,
            "pdf_downloads_max": prof.pool_size, "llm": 0}


def source_work_ids(svc: BuildServices, source: PaperRecord, st: BuildState) -> list[str]:
    """Every OpenAlex work record of the source paper (D-138): its own ID, the records of its
    DOI and arXiv DOI, and records with the same normalised title within a year. OpenAlex
    splits preprint and venue versions, and citers attach to either."""
    ids = [source.openalex_id] if source.openalex_id else []
    lookups = [d for d in (source.doi, f"10.48550/arxiv.{source.arxiv_id}"
                           if source.arxiv_id else None) if d]
    year = (source.first_version_date or source.published_date)
    for doi in dict.fromkeys(lookups):
        try:
            work = svc.openalex.work_by_doi(doi)
            st.ok("openalex")
        except HttpError as exc:
            st.failed("openalex", exc, stage="pool_source", doi=doi)
            continue
        if work is not None and work.openalex_id:
            ids.append(work.openalex_id)
    try:
        same_title = svc.openalex.works_by_title(source.title, limit=10)
        st.ok("openalex")
    except HttpError as exc:
        st.failed("openalex", exc, stage="pool_source", title=source.title)
        same_title = []
    key = normalize_title(source.title)
    for work in same_title:
        close_year = (year is None or work.year is None or abs(work.year - year.year) <= 1)
        if work.openalex_id and normalize_title(work.title) == key and close_year:
            ids.append(work.openalex_id)
    return list(dict.fromkeys(ids))


def _collect(svc: BuildServices, req: PoolRequest, st: BuildState, start: date,
             end: date) -> tuple[list[tuple[ScholarlyPaper, str]], list[dict[str, Any]],
                                 list[str], list[str]]:
    prof = svc.profile
    provider_end = min(end + DATE_SLACK, svc.today)
    found: list[tuple[ScholarlyPaper, str]] = []
    queries: list[dict[str, Any]] = []
    skips: list[str] = []

    def run(label: str, provider: str, query: str, fetch: Any,
            cap: int | None = None) -> int:
        if not st.allowed(provider):
            queries.append({"source": label, "query": query, "status": "skipped"})
            return 0
        try:
            papers = fetch()
        except HttpError as exc:
            st.failed(provider, exc, stage="pool", query=query)
            queries.append({"source": label, "query": query, "status": f"error {exc.status}"})
            return 0
        st.ok(provider)
        papers = papers[:cap] if cap is not None else papers
        found.extend((p, label) for p in papers)
        queries.append({"source": label, "query": query, "status": "ok", "found": len(papers)})
        return len(papers)

    work_ids = source_work_ids(svc, req.source, st)
    cites = "|".join(work_ids)
    if work_ids:
        run("openalex_citers", "openalex", f"cites:{cites} (ascending by date)",
            lambda: svc.openalex.citing_in_window(cites, start=start, end=provider_end,
                                                  limit=prof.pool_citers_limit))
    else:
        skips.append("openalex_citers: the source paper has no OpenAlex record")
    for cond in req.conditions:
        cond_queries = condition_queries(cond.text)
        if not cond_queries:
            skips.append(f"{cond.condition_id}: no key terms for a query")
        citer_budget = prof.pool_citer_search_limit  # up to 200 relevance-ranked per condition
        for terms in cond_queries:
            text = " ".join(terms)
            if work_ids and citer_budget > 0:
                citer_budget -= run(
                    f"openalex_citer_search:{cond.condition_id}", "openalex",
                    f"cites:{cites} search={text!r}",
                    lambda t=text, b=citer_budget: svc.openalex.citing_search_in_window(
                        cites, t, start=start, end=provider_end, limit=b), cap=citer_budget)
            run(f"openalex_search:{cond.condition_id}", "openalex", text,
                lambda t=text: svc.openalex.search_in_window(
                    t, start=start, end=provider_end, limit=prof.pool_search_limit))
            if svc.arxiv is None:
                skips.append("arxiv_search: no arXiv client")
            else:
                arxiv = svc.arxiv
                q = arxiv_query(terms)
                run(f"arxiv_search:{cond.condition_id}", "arxiv", q,
                    lambda q=q, a=arxiv: a.search(q, start=start, end=end,
                                                  limit=prof.pool_search_limit))
            if bool(svc.s2.headers):
                run(f"semantic_scholar_search:{cond.condition_id}", "semantic_scholar", text,
                    lambda t=text: svc.s2.search(t, limit=prof.pool_search_limit))
    if not bool(svc.s2.headers):
        skips.append("semantic_scholar: skipped (no API key; unauthenticated requests are "
                     "throttled with HTTP 429, so it does not work here)")
    return found, queries, skips, work_ids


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
    pid = pool_id_for(req.gap.gap_id, req.as_of, svc.profile.name, frozen_ids, req.size)
    cap = req.size or svc.profile.pool_size
    if (stored := _stored(svc.engine, pid)) is not None:
        return stored
    start, end = req.source_available + timedelta(days=1), req.as_of
    if end < start:
        raise ValueError(f"as_of {end} is not after the source available_date "
                         f"{req.source_available}")
    st = BuildState(echo=svc.echo, http=svc.http, hosts=provider_hosts(svc))
    found, queries, skips, work_ids = _collect(svc, req, st, start, end)
    per_source = Counter(label.split(":")[0] for _, label in found)
    # A merged record with no DOI, no arXiv ID and no year has no paper ID; it used to raise
    # here and leave the whole gap without a verdict (DOMAIN_EXPANSION_LOG Phase 4a). Only
    # such records are dropped, so every pool that built before is unchanged.
    merged = dedup([p for p, _ in found])
    no_id = [c for c in merged if not has_paper_id(c)]
    if no_id:
        st.counts["pool_records_without_id"] += len(no_id)
    canon = [c for c in merged if has_paper_id(c) and c.paper_id != req.source.paper_id]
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
    selected = ranked[:cap]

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
        "source_work_ids": work_ids,
        "candidates_per_source": dict(sorted(per_source.items())),
        "candidates_after_dedup": len(canon), "in_window": len(in_window),
        "skipped": dict(sorted(skipped.items())), "selected": len(selected),
        "cap": cap,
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


# -- Phase 4B: passages of a pool at an as_of (E2 retrieval for E5) -------------------------

DENSE_CANDIDATES = 60
DISCOVERY_SOURCES = ("openalex_citers", "openalex_citer_search", "openalex_search",
                     "arxiv_search", "semantic_scholar_search")
# A skip that is configuration, not a failure: it does not make coverage inadequate (D-152).
CONFIGURED_SKIPS = ("semantic_scholar: skipped (no API key",)


@dataclass(frozen=True)
class PoolPassage:
    chunk: Chunk
    paper: PaperRecord
    rerank: float
    abstract_only: bool
    available_date: date | None
    cites_source: bool


@dataclass
class PoolPassages:
    by_condition: dict[str, list[PoolPassage]]
    full_text_papers: int
    papers_at_as_of: int
    sources_used: int
    affecting_skips: list[str]
    excluded_source_versions: list[str]


# How a pool's passages are ranked: the dense query of the search mode, DENSE_CANDIDATES, then
# the cross-encoder sorted by (-score, chunk_id). Any change to that method needs a new
# version, so stored rankings of the old method are not reused (D-186).
#   ann:   the query as before D-188. The planner may take the HNSW index path, which filters
#          to the pool after the scan and can return far fewer than DENSE_CANDIDATES
#          (docs/INDEX_FINDING.md).
#   exact: the pool's chunks first (a materialised CTE the index cannot serve), then exact
#          cosine distance, ties by chunk ID.
PoolSearch = Literal["exact", "ann"]
POOL_SEARCH_MODES: tuple[PoolSearch, ...] = ("exact", "ann")
RANKING_VERSIONS: dict[str, str] = {"ann": "pool-rank-1", "exact": "pool-rank-2-exact"}
RANKING_VERSION = RANKING_VERSIONS["ann"]
_DENSE_SQL: dict[str, str] = {
    "ann": ("SELECT chunk_id FROM chunks WHERE chunk_id IN :ids "
            "ORDER BY embedding <=> CAST(:q AS vector) LIMIT :n"),
    "exact": ("WITH pool AS MATERIALIZED (SELECT chunk_id, embedding FROM chunks "
              "WHERE chunk_id IN :ids) "
              "SELECT chunk_id FROM pool ORDER BY embedding <=> CAST(:q AS vector), chunk_id "
              "LIMIT :n"),
}


def dense_candidates(conn: Connection, vec: Sequence[float], ids: Sequence[str], n: int,
                     search: PoolSearch) -> list[str]:
    """The `n` chunk IDs among `ids` nearest to `vec`, by the given search mode."""
    if search not in _DENSE_SQL:
        raise ValueError(f"pool search must be one of {POOL_SEARCH_MODES}, not {search!r}")
    stmt = text(_DENSE_SQL[search]).bindparams(bindparam("ids", expanding=True))
    return [r[0] for r in conn.execute(stmt, {
        "q": "[" + ",".join(f"{x:.7f}" for x in vec) + "]", "ids": sorted(ids), "n": n}).all()]
logger = get_logger("pool")


def _model_of(model: Any) -> str:
    return str(getattr(model, "model_id", None) or type(model).__name__)


def ranking_id(pool_id: str, condition: ClosureCondition, as_of: date, k: int, source_id: str,
               embedder: Any, reranker: Any, query_instruction: str,
               search: PoolSearch) -> str:
    """The key of one stored ranking: everything the ranking depends on except the corpus,
    which a pool fixes (its papers are stored and append-only)."""
    parts = [pool_id, condition.condition_id,
             hashlib.sha256(condition.text.encode("utf-8")).hexdigest(), as_of.isoformat(), k,
             source_id, RANKING_VERSIONS[search], _model_of(embedder), _model_of(reranker),
             query_instruction]
    return "PR-" + hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()[:16]


class StoredRankingMismatch(RuntimeError):
    """A stored ranking names a chunk the pool no longer offers; the gap is reported
    incomplete rather than ranked again (a new ranking would not match the stored prompts)."""


def _load_ranking(engine: Engine, rid: str) -> PoolRankingRow | None:
    with Session(engine) as session:
        return session.get(PoolRankingRow, rid)


def _store_ranking(engine: Engine, row: dict[str, Any]) -> None:
    with Session(engine) as session, session.begin():
        session.execute(pg_insert(PoolRankingRow).values(**row).on_conflict_do_nothing())


def pool_passages(engine: Engine, embedder: Any, reranker: Reranker, pool_id: str,
                  as_of: date, conditions: Sequence[ClosureCondition], source: PaperRecord,
                  k: int, *, search: PoolSearch, query_instruction: str = "",
                  run_id: str | None = None, is_mock: bool = False) -> PoolPassages:
    """The top `k` passages per condition among the pool's selected papers available at
    `as_of`: dense candidates from the stored embeddings, then the cross-encoder. Passages of
    the source paper and of its versions (same normalised title) are excluded (V2).

    With a `run_id` (E5 runs and replays), the ranking of each condition is stored the first
    time and read back afterwards, so later runs offer the same passages in the same order
    (D-186). Without one (baselines B1/B2) nothing is stored or read. `search` picks the
    dense step (`exact` or `ann`, D-188); a stored ranking is only reused by the same mode."""
    stored = _stored(engine, pool_id)
    if stored is None:
        raise KeyError(pool_id)
    papers = pool_papers_as_of(engine, pool_id, as_of)
    with Session(engine) as session:
        records = {r.paper_id: r for r in repository.load_in(
            session, PaperRecord, "paper_id", [p["paper_id"] for p in papers])}
    key = normalize_title(source.title)
    excluded = [pid for pid, r in records.items()
                if pid == source.paper_id or normalize_title(r.title) == key]
    usable = [p for p in papers if p["paper_id"] not in excluded and p["document_id"]]
    doc_ids = [p["document_id"] for p in usable]
    meta = {p["document_id"]: p for p in usable}
    with Session(engine) as session:
        chunk_ids = list(session.scalars(select(ChunkRow.chunk_id).where(
            ChunkRow.document_id.in_(doc_ids or ["none"]),
            ChunkRow.chunker_version == CHUNKER_VERSION,
            ChunkRow.embedding.is_not(None))))
        chunks = {c.chunk_id: c for c in repository.load_in(session, Chunk, "chunk_id",
                                                             chunk_ids)}
    by_condition: dict[str, list[PoolPassage]] = {}
    for cond in conditions:
        if not chunks:
            by_condition[cond.condition_id] = []
            continue
        rid = ranking_id(pool_id, cond, as_of, k, source.paper_id, embedder, reranker,
                         query_instruction, search) if run_id is not None else None
        stored_row = _load_ranking(engine, rid) if rid is not None else None
        if stored_row is not None:
            ranked = [(cid, float(score)) for cid, _rank, score in stored_row.ranked]
            missing = [cid for cid, _ in ranked if cid not in chunks]
            if missing:
                raise StoredRankingMismatch(f"{rid}: {len(missing)} stored chunk(s) are not "
                                            f"in pool {pool_id} at {as_of}")
        else:
            vec = embedder.embed([query_instruction + cond.text])[0]
            with engine.connect() as conn:
                dense = dense_candidates(conn, vec, list(chunks), DENSE_CANDIDATES, search)
            scores = reranker.score(cond.text, [chunks[c].text for c in dense]) if dense else []
            ranked = [(cid, float(score)) for cid, score in sorted(
                zip(dense, scores, strict=True), key=lambda x: (-x[1], x[0]))[:k]]
            if rid is not None and run_id is not None:
                _store_ranking(engine, {
                    "ranking_id": rid, "pool_id": pool_id, "condition_id": cond.condition_id,
                    "as_of": as_of, "k": k, "ranking_version": RANKING_VERSIONS[search],
                    "embedder_model": _model_of(embedder),
                    "reranker_model": _model_of(reranker), "dense_ids": dense,
                    "ranked": [[cid, i + 1, score] for i, (cid, score) in enumerate(ranked)],
                    "created_at": utc_now(), "run_id": run_id, "is_mock": is_mock})
        if rid is not None:
            log_event(logger, "pool_ranking", ranking_id=rid, pool_id=pool_id,
                      condition_id=cond.condition_id, as_of=as_of.isoformat(),
                      search=search, reused=stored_row is not None, passages=len(ranked))
        out = []
        for cid, score in ranked:
            chunk = chunks[cid]
            info = meta[chunk.document_id]
            # A document shared by two records of one paper keeps the ID of the record it
            # was first chunked under; the passage then belongs to the pool paper that owns
            # the document (TH-I01 KeyError, D-186).
            paper = records.get(chunk.paper_id) or records[info["paper_id"]]
            out.append(PoolPassage(
                chunk=chunk, paper=paper, rerank=score,
                abstract_only=bool(info["abstract_only"]),
                available_date=info["available_date"],
                cites_source=bool({"openalex_citers", "openalex_citer_search"}
                                  & set(info["sources"]))))
        by_condition[cond.condition_id] = out
    coverage = stored.coverage
    sources_used = sum(1 for s in DISCOVERY_SOURCES
                       if (coverage.get("candidates_per_source") or {}).get(s))
    skips = [s for s in coverage.get("source_skips", [])
             if not s.startswith(CONFIGURED_SKIPS)]
    skips += [f"provider failure {e.get('provider')} {e.get('status')}"
              for e in coverage.get("errors", [])]
    skips += [f"provider disabled {p}" for p in coverage.get("providers_disabled_after_429", [])]
    return PoolPassages(
        by_condition=by_condition,
        full_text_papers=sum(1 for p in usable if p["abstract_only"] is False),
        papers_at_as_of=len(usable), sources_used=sources_used, affecting_skips=skips,
        excluded_source_versions=excluded)


def pool_top_passages(engine: Engine, embedder: Any, reranker: Reranker, pool_id: str,
                      as_of: date, query: str, source: PaperRecord, k: int, *,
                      exclude_source_versions: bool, search: PoolSearch,
                      query_instruction: str = "") -> list[PoolPassage]:
    """The top `k` pool passages at `as_of` for one free-text query (baselines B1/B2).
    B1 keeps passages of the source paper's versions (`exclude_source_versions=False`)."""
    pseudo = ClosureCondition(
        condition_id="K-query", gap_id="G-query", text=query, required=True,
        review_state="FROZEN", frozen_at=utc_now(), version=1, run_id="R-query",
        created_at=utc_now(), producer="e2_corpus@pool", is_mock=False)
    if exclude_source_versions:
        found = pool_passages(engine, embedder, reranker, pool_id, as_of, [pseudo], source, k,
                              search=search, query_instruction=query_instruction)
        return found.by_condition["K-query"]
    nobody = source.model_copy(update={"paper_id": "P-none", "title": "\u0000"})
    found = pool_passages(engine, embedder, reranker, pool_id, as_of, [pseudo], nobody, k,
                          search=search, query_instruction=query_instruction)
    return found.by_condition["K-query"]
