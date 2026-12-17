"""Corpus snapshot build (Phase 2 H, docs/PLAN_ADDENDUM_2.md B1-B8).

Stages: discover (OpenAlex and Semantic Scholar, one slice per year), force-include gold
papers, dedup, relevance filter, enrichment and retraction checks, open-access share
report, store papers, fetch OA PDFs, parse, chunk, embed, citations, snapshot, BM25,
manifest. Every stage is idempotent: HTTP responses are cached, rows are inserted with
ON CONFLICT DO NOTHING on deterministic IDs, PDFs are stored by hash, parsed documents and
embedded chunks are skipped, so rerunning the command resumes where it stopped.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from sqlalchemy import Engine, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from adapters.embedder import Embedder
from adapters.http_client import CachedHttp, HttpError
from adapters.scholarly import CitationRecord, ScholarlyPaper
from adapters.scholarly.arxiv import ArxivClient
from adapters.scholarly.crossref import CrossrefClient
from adapters.scholarly.ids import ARXIV_DOI_PREFIX, arxiv_doi
from adapters.scholarly.openalex import OpenAlexClient
from adapters.scholarly.semantic_scholar import SemanticScholarClient, assess_citing_date
from contracts import Chunk, Document, PaperRecord
from contracts.ids import chunk_id, document_id, paper_id
from core.config import DepthProfile, Settings, config_hash
from core.db import repository
from core.db.models import (
    ChunkRow,
    CitationEdgeRow,
    DocumentParseRow,
    DocumentRow,
    DocumentTextRow,
    PaperMetadataRow,
    PdfAcquisitionRow,
    SnapshotPaperRow,
    SnapshotRow,
)
from core.provenance import producer_name, stamp, utc_now
from engines.e2_corpus.chunking import CHUNKER_VERSION, chunk_document
from engines.e2_corpus.date_store import resolve_dates
from engines.e2_corpus.dates import RESOLVER_VERSION
from engines.e2_corpus.dedup import CanonicalPaper, dedup
from engines.e2_corpus.index import CITATION_CONTEXT, bm25_tokens, save_bm25
from engines.e2_corpus.parse import PARSER_VERSION, parse_pdf
from engines.e2_corpus.pdf_fetch import (
    FetchOutcome,
    FetchPolicy,
    fetch_pdf,
    interleave_by_host,
    pdf_candidates,
)
from eval.gold_loaders import PaperRef, load_gap_rows, load_ideas

ENGINE = "e2_corpus"
VERSION = "0.2.0"
CONTEXT_PARSER = "semantic-scholar-contexts"
CONTEXT_CHUNKER = "citation-context-0.1"


@dataclass(frozen=True)
class DomainSpec:
    name: str
    label: str
    queries: list[str]
    # Idea snapshots (build_snapshot_for_idea) also search arXiv and keep only papers with an
    # abstract; domain snapshots from domains.yaml keep the defaults and are unchanged.
    sources: tuple[str, ...] = ("openalex", "semantic_scholar")
    require_abstract: bool = False
    # Registry fields (data/snapshots/domains.yaml). The defaults keep the original scm and nlp
    # builds unchanged; routing and reports read id, description and measured.
    id: str = ""
    description: str = ""
    measured: bool = False
    evidence_mode: str = "full_text"
    target_size: int = 60
    arxiv_categories: tuple[str, ...] = ()
    discovery_candidates: int | None = None   # None: the profile's discovery budget
    prefer_arxiv: bool = False                # take arXiv-readable relevant papers first
    snapshot: str | None = None               # pinned snapshot for routing (else the newest)


def load_domains(path: Path) -> dict[str, DomainSpec]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    out: dict[str, DomainSpec] = {}
    for name, spec in raw["domains"].items():
        extra: dict[str, Any] = {}
        if "sources" in spec:
            extra["sources"] = tuple(spec["sources"])
        out[name] = DomainSpec(
            name, spec["label"], list(spec["queries"]), id=spec.get("id", ""),
            description=" ".join(str(spec.get("description", "")).split()),
            measured=bool(spec.get("measured", False)),
            evidence_mode=spec.get("evidence_mode", "full_text"),
            target_size=int(spec.get("target_size", 60)),
            arxiv_categories=tuple(spec.get("arxiv_categories") or ()),
            discovery_candidates=spec.get("discovery_candidates"),
            prefer_arxiv=bool(spec.get("prefer_arxiv", False)),
            snapshot=spec.get("snapshot"), **extra)
    return out


def snapshot_id_for(domain: str, as_of: date, cfg_hash: str, paper_ids: Sequence[str]) -> str:
    key = "|".join([domain, as_of.isoformat(), cfg_hash, ",".join(sorted(paper_ids))])
    return "S-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


@dataclass
class BuildServices:
    settings: Settings
    profile: DepthProfile
    engine: Engine
    openalex: OpenAlexClient
    s2: SemanticScholarClient
    crossref: CrossrefClient
    http: Any
    embedder: Embedder
    echo: Callable[[str], None]
    today: date
    run_id: str
    is_mock: bool = False
    arxiv: ArxivClient | None = None


@dataclass
class BuildRequest:
    domain: str
    snapshot_as_of: date
    limit: int
    with_citations: bool = True
    gold_dir: Path | None = None
    # Seconds allowed for PDF fetching; past it the rest stay abstract-only and the build is
    # marked partial (domain snapshots, build-domain-snapshot). None: no limit (as before).
    fetch_budget_s: float | None = None
    # Concurrent fetching (domain and topic snapshots): workers > 1 uses FetchPolicy (per-host
    # limit, per-file cap, host circuit breaker, arXiv first). 1: the original serial loop.
    fetch_workers: int = 1
    fetch_policy: FetchPolicy | None = None
    # Search each provider in its own thread (domain and topic snapshots). The candidates are
    # put back in the serial order, so selection is the same as a serial run would give.
    parallel_discovery: bool = False


@dataclass
class _Selection:
    paper: CanonicalPaper
    forced: bool
    relevance: float | None


BREAKER_LIMIT = 3


@dataclass
class BuildState:
    """Per-build counters and failure lists. A provider that answers HTTP 429 three times in
    a row (after its own retries) is skipped for the rest of the build, and the manifest
    records it, so a throttled API degrades the build instead of stalling it."""

    echo: Callable[[str], None] = print
    counts: Counter[str] = field(default_factory=Counter)
    provider_failures: list[dict[str, Any]] = field(default_factory=list)
    gold_missing: list[str] = field(default_factory=list)
    pdf_failures: list[dict[str, Any]] = field(default_factory=list)
    parse_failures: list[dict[str, Any]] = field(default_factory=list)
    quarantine: list[dict[str, Any]] = field(default_factory=list)
    documents: dict[str, str] = field(default_factory=dict)  # paper_id -> document_id
    consecutive_429: Counter[str] = field(default_factory=Counter)
    disabled: set[str] = field(default_factory=set)
    # With the shared HTTP client and provider hosts, a disabled provider is switched to
    # cache-only instead of being skipped outright (D-114).
    http: CachedHttp | None = None
    hosts: dict[str, str] = field(default_factory=dict)

    def allowed(self, provider: str) -> bool:
        if provider in self.disabled and not self._cache_only(provider):
            self.counts[f"skipped_{provider}"] += 1
            return False
        return True

    def _cache_only(self, provider: str) -> bool:
        return self.http is not None and provider in self.hosts

    def ok(self, provider: str) -> None:
        self.consecutive_429[provider] = 0

    def failed(self, provider: str, exc: HttpError, **context: Any) -> None:
        if provider in self.disabled and exc.status is None and "offline" in str(exc):
            self.counts[f"skipped_{provider}"] += 1
            return
        self.provider_failures.append({"provider": provider, "status": exc.status, **context})
        if exc.status != 429:
            return
        self.consecutive_429[provider] += 1
        if self.consecutive_429[provider] >= BREAKER_LIMIT and provider not in self.disabled:
            self.disabled.add(provider)
            if self.http is not None and provider in self.hosts:
                self.http.offline_hosts.add(self.hosts[provider])
            self.echo(f"      WARNING: {provider} returned HTTP 429 {BREAKER_LIMIT} times in a "
                      "row; skipping it for the rest of this build (see manifest).")


def provider_hosts(svc: BuildServices) -> dict[str, str]:
    return {client.name: urlsplit(client.base_url).hostname or ""
            for client in (svc.openalex, svc.s2, svc.crossref)}


def _prov(svc: BuildServices) -> dict[str, Any]:
    return stamp(run_id=svc.run_id, producer=producer_name(ENGINE, VERSION), is_mock=svc.is_mock)


def _available(p: CanonicalPaper | ScholarlyPaper) -> date | None:
    return p.first_version_date or p.published_date


def _not_after(p: ScholarlyPaper, as_of: date) -> bool:
    when = _available(p)
    return when is None or when <= as_of


# -- discovery ----------------------------------------------------------------------------

def discover_parallel(svc: BuildServices, spec: DomainSpec, req: BuildRequest,
                      st: BuildState) -> list[ScholarlyPaper]:
    """`discover` with one thread per provider. Providers have separate hosts, so their
    rate limits do not interact; each thread runs its own queries in the serial order and the
    results are then joined in exactly the order `discover` would produce."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    years = list(range(svc.settings.discovery_start_year, req.snapshot_as_of.year + 1))
    budget = spec.discovery_candidates or svc.profile.discovery_candidates_per_domain
    per_slice = max(1, math.ceil(budget / (len(spec.queries) * len(years))))
    lock = threading.Lock()
    results: dict[tuple[str, int, str], list[ScholarlyPaper]] = {}

    def run_provider(client: Any) -> None:
        for query in spec.queries:
            for year in years:
                with lock:
                    if not st.allowed(client.name):
                        continue
                try:
                    papers = client.search(query, year=year, limit=per_slice)
                except HttpError as exc:
                    with lock:
                        st.failed(client.name, exc, query=query, year=year)
                    continue
                with lock:
                    st.ok(client.name)
                    st.counts[f"discovered_{client.name}"] += len(papers)
                results[(query, year, client.name)] = papers

    arxiv_results: dict[str, list[ScholarlyPaper]] = {}

    def run_arxiv() -> None:
        assert svc.arxiv is not None
        start = date(svc.settings.discovery_start_year, 1, 1)
        per_query = max(1, math.ceil(budget / len(spec.queries)))
        for query in spec.queries:
            with lock:
                if not st.allowed("arxiv"):
                    break
            try:
                papers = svc.arxiv.search(query, start=start, end=req.snapshot_as_of,
                                          limit=per_query, categories=spec.arxiv_categories)
            except HttpError as exc:
                with lock:
                    st.failed("arxiv", exc, query=query)
                continue
            with lock:
                st.ok("arxiv")
                st.counts["discovered_arxiv"] += len(papers)
            arxiv_results[query] = papers

    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="discover") as pool:
        futures = [pool.submit(run_provider, c) for c in (svc.openalex, svc.s2)]
        if "arxiv" in spec.sources and svc.arxiv is not None:
            futures.append(pool.submit(run_arxiv))
        for fut in futures:
            fut.result()
    found: list[ScholarlyPaper] = []
    for query in spec.queries:
        for year in years:
            for client in (svc.openalex, svc.s2):
                found += [p for p in results.get((query, year, client.name), [])
                          if p.title and _not_after(p, req.snapshot_as_of)]
    for query in spec.queries:
        found += [p for p in arxiv_results.get(query, [])
                  if p.title and _not_after(p, req.snapshot_as_of)]
    return found


def discover(svc: BuildServices, spec: DomainSpec, req: BuildRequest,
             st: BuildState) -> list[ScholarlyPaper]:
    if req.parallel_discovery:
        return discover_parallel(svc, spec, req, st)
    years = list(range(svc.settings.discovery_start_year, req.snapshot_as_of.year + 1))
    budget = spec.discovery_candidates or svc.profile.discovery_candidates_per_domain
    per_slice = max(1, math.ceil(budget / (len(spec.queries) * len(years))))
    found: list[ScholarlyPaper] = []
    for query in spec.queries:
        for year in years:
            for client in (svc.openalex, svc.s2):
                if not st.allowed(client.name):
                    continue
                try:
                    papers = client.search(query, year=year, limit=per_slice)
                except HttpError as exc:
                    st.failed(client.name, exc, query=query, year=year)
                    continue
                st.ok(client.name)
                st.counts[f"discovered_{client.name}"] += len(papers)
                found += [p for p in papers if p.title and _not_after(p, req.snapshot_as_of)]
    if "arxiv" in spec.sources and svc.arxiv is not None:
        start = date(svc.settings.discovery_start_year, 1, 1)
        per_query = max(1, math.ceil(budget / len(spec.queries)))
        for query in spec.queries:
            if not st.allowed("arxiv"):
                break
            try:
                papers = svc.arxiv.search(query, start=start, end=req.snapshot_as_of,
                                          limit=per_query,
                                          categories=spec.arxiv_categories)
            except HttpError as exc:
                st.failed("arxiv", exc, query=query)
                continue
            st.ok("arxiv")
            st.counts["discovered_arxiv"] += len(papers)
            found += [p for p in papers if p.title and _not_after(p, req.snapshot_as_of)]
    return found


def gold_papers(svc: BuildServices, spec: DomainSpec, gold_dir: Path | None,
                st: BuildState) -> list[ScholarlyPaper]:
    if gold_dir is None or not gold_dir.exists():
        return []
    rows = [r for r in load_gap_rows(gold_dir).valid if r.domain == spec.name]
    ideas = [i for i in load_ideas(gold_dir).valid if i.domain == spec.name]
    # Gap-row source papers and the ideas' anticipating papers only. Closing papers are gold
    # answers and never shape discovery (Addendum 4 D1, D-125).
    refs: list[PaperRef] = list(dict.fromkeys(
        [r.source_paper for r in rows]
        + [i.anticipating_paper for i in ideas if i.anticipating_paper is not None]))
    out = []
    for ref in refs:
        paper: ScholarlyPaper | None = None
        if st.allowed("openalex"):
            try:
                paper = (svc.openalex.work_by_arxiv(ref.value) if ref.kind == "arxiv"
                         else svc.openalex.work_by_doi(ref.value))
                st.ok("openalex")
            except HttpError as exc:
                st.failed("openalex", exc, gold=str(ref))
        if paper is None and st.allowed("semantic_scholar"):
            try:
                key = f"ARXIV:{ref.value}" if ref.kind == "arxiv" else f"DOI:{ref.value}"
                paper = svc.s2.batch([key])[0]
                st.ok("semantic_scholar")
            except HttpError as exc:
                st.failed("semantic_scholar", exc, gold=str(ref))
        if paper is None:
            st.gold_missing.append(str(ref))
            continue
        if ref.kind == "arxiv" and not paper.arxiv_id:
            paper = paper.model_copy(update={"arxiv_id": ref.value})
        out.append(paper)
    st.counts["gold_refs"] = len(refs)
    return out


def select_relevant(svc: BuildServices, spec: DomainSpec, papers: list[CanonicalPaper],
                    forced: set[str], limit: int, st: BuildState) -> list[_Selection]:
    if spec.require_abstract:
        st.counts["dropped_no_abstract"] = sum(1 for p in papers if not (p.abstract or "").strip()
                                               and p.paper_id not in forced)
        papers = [p for p in papers if (p.abstract or "").strip() or p.paper_id in forced]
    if not papers:
        return []
    instruction = svc.settings.embedder_query_instruction
    seeds = svc.embedder.embed([instruction + q for q in spec.queries])
    vectors = svc.embedder.embed([f"{p.title}. {p.abstract or ''}" for p in papers])
    scored = []
    for paper, vec in zip(papers, vectors, strict=True):
        score = max(sum(a * b for a, b in zip(vec, seed, strict=True)) for seed in seeds)
        scored.append((paper, score))
    keep_forced = [_Selection(p, True, s) for p, s in scored if p.paper_id in forced]
    relevant = sorted(((p, s) for p, s in scored if p.paper_id not in forced
                       and s >= svc.settings.relevance_min_score),
                      key=lambda t: (-t[1], t[0].paper_id))
    if spec.prefer_arxiv:  # relevant arXiv-readable papers first, each group by score
        relevant.sort(key=lambda t: t[0].arxiv_id is None)
        st.counts["relevant_arxiv"] = sum(1 for p, _ in relevant if p.arxiv_id)
    st.counts["relevant"] = len(relevant) + len(keep_forced)
    room = max(0, limit - len(keep_forced))
    return keep_forced + [_Selection(p, False, s) for p, s in relevant[:room]]


def enrich(svc: BuildServices, selected: list[_Selection], st: BuildState) -> None:
    missing = [s.paper for s in selected if not s.paper.s2_id and (s.paper.doi or
                                                                   s.paper.arxiv_id)]
    refs = [f"DOI:{p.doi}" if p.doi and not p.doi.startswith(ARXIV_DOI_PREFIX)
            else f"ARXIV:{p.arxiv_id}" if p.arxiv_id else f"DOI:{p.doi}" for p in missing]
    if refs and st.allowed("semantic_scholar"):
        try:
            for paper, found in zip(missing, svc.s2.batch(refs), strict=True):
                if found is not None:
                    paper.s2_id = found.s2_id
                    paper.citation_counts.update(found.citation_counts)
                    paper.abstract = paper.abstract or found.abstract
            st.ok("semantic_scholar")
        except HttpError as exc:
            st.failed("semantic_scholar", exc, stage="batch")
    for sel in selected:
        doi = sel.paper.doi
        if not doi or doi.startswith(ARXIV_DOI_PREFIX) or not st.allowed("crossref"):
            continue
        try:
            work = svc.crossref.work(doi)
            st.ok("crossref")
        except HttpError as exc:
            st.failed("crossref", exc, doi=doi)
            continue
        if work is not None and work.is_retracted:
            sel.paper.is_retracted = True
            if "crossref" not in sel.paper.retraction_sources:
                sel.paper.retraction_sources.append("crossref")


# -- storage ------------------------------------------------------------------------------

def _paper_record(svc: BuildServices, p: CanonicalPaper) -> PaperRecord:
    license_ = next((loc.license for loc in p.oa_locations if loc.license), None)
    return PaperRecord(
        paper_id=p.paper_id, doi=p.doi, arxiv_id=p.arxiv_id, openalex_id=p.openalex_id,
        s2_id=p.s2_id, title=p.title, authors=p.authors, venue=p.venue,
        first_version_date=p.first_version_date, published_date=p.published_date,
        date_source=p.date_source, version_links=p.version_links,
        retraction_status="retracted" if p.is_retracted else "not_retracted",
        oa_pdf_url=next((loc.pdf_url for loc in p.oa_locations if loc.pdf_url), None),
        license=license_, **_prov(svc))


def _upsert_metadata(session: Session, svc: BuildServices, p: CanonicalPaper) -> None:
    suspect = bool(p.first_version_date and p.first_version_date > svc.today)
    values = {
        "paper_id": p.paper_id, "provider_ids": p.provider_ids,
        "citation_counts": p.citation_counts, "publication_status": p.publication_status,
        "date_suspect": suspect, "date_note": "date after access date" if suspect else None,
        "retraction_sources": p.retraction_sources,
        "oa_locations": [loc.model_dump() for loc in p.oa_locations], "abstract": p.abstract,
        "raw": [{"provider": r.provider, "record": r.raw} for r in p.records], **_prov(svc)}
    stmt = pg_insert(PaperMetadataRow).values(**values)
    refresh = {k: stmt.excluded[k] for k in ("provider_ids", "citation_counts",
                                              "publication_status", "retraction_sources",
                                              "oa_locations", "abstract", "raw")}
    session.execute(stmt.on_conflict_do_update(index_elements=["paper_id"], set_=refresh))


def store_papers(svc: BuildServices, selected: list[_Selection]) -> None:
    with Session(svc.engine) as session, session.begin():
        repository.insert_many(session, [_paper_record(svc, s.paper) for s in selected])
        for sel in selected:
            _upsert_metadata(session, svc, sel.paper)


def _prior_attempts(svc: BuildServices, paper_id: str) -> list[dict[str, Any]]:
    with Session(svc.engine) as session:
        return [{c.key: getattr(row, c.key) for c in PdfAcquisitionRow.__table__.columns}
                for row in session.scalars(select(PdfAcquisitionRow).where(
                    PdfAcquisitionRow.paper_id == paper_id))]


def _record_fetch(svc: BuildServices, p: CanonicalPaper, outcome: FetchOutcome,
                  st: BuildState) -> None:
    """Store the attempts, then parse a fetched PDF (main thread, one paper at a time)."""
    if outcome.attempts:
        with Session(svc.engine) as session, session.begin():
            for attempt in outcome.attempts:
                row = {**attempt, **_prov(svc)}
                stmt = pg_insert(PdfAcquisitionRow).values(**row)
                session.execute(stmt.on_conflict_do_update(
                    index_elements=["paper_id", "pdf_url"],
                    set_={k: stmt.excluded[k] for k in row if k not in {"paper_id",
                                                                        "pdf_url"}}))
    if outcome.status == "skipped_host":
        st.counts["pdf_skipped_host_breaker"] += 1
        return
    if outcome.status != "ok" or outcome.path is None or outcome.document_id is None:
        st.counts["pdf_failed"] += 1
        st.pdf_failures.append({"paper_id": p.paper_id, "title": p.title,
                                "attempts": [{"url": a["pdf_url"], "status": a["status"],
                                              "http_status": a.get("http_status")}
                                             for a in outcome.attempts]})
        return
    st.counts["pdf_fetched"] += 1
    st.documents[p.paper_id] = outcome.document_id
    _parse_one(svc, p, outcome.document_id, outcome.path, st)


def fetch_and_parse_concurrent(svc: BuildServices, selected: list[_Selection], st: BuildState,
                               budget_s: float | None, workers: int,
                               policy: FetchPolicy) -> None:
    """Downloads run in `workers` threads (the policy limits each host); storing and parsing
    stay on this thread in completion order. arXiv-readable papers are scheduled first. Past
    the time budget nothing new starts; papers not fetched stay abstract-only. Papers are
    taken round-robin over their first host, so the workers spread over hosts."""
    from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

    pdf_dir = svc.settings.pdfs_dir
    deadline = time.monotonic() + budget_s if budget_s is not None else None
    queue = interleave_by_host(
        selected, lambda sel: policy.first_host(pdf_candidates(sel.paper.oa_locations,
                                                               sel.paper.arxiv_id)))
    pending: dict[Future[FetchOutcome], CanonicalPaper] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pdf") as pool:
        items = iter(queue)
        exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < workers:
                sel = next(items, None)
                if sel is None:
                    exhausted = True
                    break
                p = sel.paper
                if deadline is not None and time.monotonic() > deadline:
                    st.counts["pdf_skipped_time_budget"] += 1
                    continue
                candidates = pdf_candidates(p.oa_locations, p.arxiv_id)
                if not candidates:
                    st.counts["no_oa_location"] += 1
                    continue
                prior = _prior_attempts(svc, p.paper_id)
                pending[pool.submit(fetch_pdf, p.paper_id, candidates, svc.http, pdf_dir,
                                    prior, policy)] = p
            if not pending:
                continue
            finished, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for fut in finished:
                p = pending.pop(fut)
                try:
                    outcome = fut.result()
                except Exception as exc:  # noqa: BLE001 - one paper's failure is counted
                    st.counts["pdf_failed"] += 1
                    st.pdf_failures.append({"paper_id": p.paper_id, "title": p.title,
                                            "attempts": [], "error": str(exc)[:200]})
                    continue
                _record_fetch(svc, p, outcome, st)
                done += 1
                if done % 10 == 0:
                    svc.echo(f"  fetched and parsed {done} papers ({len(pending)} in flight)")
    if policy.open_hosts():
        st.counts["hosts_skipped_by_breaker"] = len(policy.open_hosts())
        svc.echo(f"      circuit breaker opened for: {', '.join(policy.open_hosts())}")


def fetch_and_parse(svc: BuildServices, selected: list[_Selection], st: BuildState,
                    budget_s: float | None = None) -> None:
    pdf_dir = svc.settings.pdfs_dir
    deadline = time.monotonic() + budget_s if budget_s is not None else None
    for n, sel in enumerate(selected, start=1):
        p = sel.paper
        if deadline is not None and time.monotonic() > deadline:
            st.counts["pdf_skipped_time_budget"] += 1
            continue
        candidates = pdf_candidates(p.oa_locations, p.arxiv_id)
        if not candidates:
            st.counts["no_oa_location"] += 1
            continue
        with Session(svc.engine) as session:
            prior = [{c.key: getattr(row, c.key) for c in PdfAcquisitionRow.__table__.columns}
                     for row in session.scalars(select(PdfAcquisitionRow).where(
                         PdfAcquisitionRow.paper_id == p.paper_id))]
        outcome = fetch_pdf(p.paper_id, candidates, svc.http, pdf_dir, prior)
        if outcome.attempts:
            with Session(svc.engine) as session, session.begin():
                for attempt in outcome.attempts:
                    row = {**attempt, **_prov(svc)}
                    stmt = pg_insert(PdfAcquisitionRow).values(**row)
                    session.execute(stmt.on_conflict_do_update(
                        index_elements=["paper_id", "pdf_url"],
                        set_={k: stmt.excluded[k] for k in row if k not in {"paper_id",
                                                                            "pdf_url"}}))
        if outcome.status != "ok" or outcome.path is None or outcome.document_id is None:
            st.counts["pdf_failed"] += 1
            st.pdf_failures.append({"paper_id": p.paper_id, "title": p.title,
                                    "attempts": [{"url": a["pdf_url"], "status": a["status"],
                                                  "http_status": a.get("http_status")}
                                                 for a in outcome.attempts]})
            continue
        st.counts["pdf_fetched"] += 1
        st.documents[p.paper_id] = outcome.document_id
        _parse_one(svc, p, outcome.document_id, outcome.path, st)
        if n % 10 == 0:
            svc.echo(f"  fetched and parsed {n}/{len(selected)} papers")


def _parse_one(svc: BuildServices, p: CanonicalPaper, did: str, path: Path,
               st: BuildState) -> None:
    """Parse once per (document, parser version). An earlier parser version's text and chunks
    stay as they are; this version's parse is added beside them (D-096)."""
    with Session(svc.engine) as session:
        done = session.get(DocumentParseRow, (did, PARSER_VERSION))
        existing = session.get(DocumentRow, did)
    if done is not None:
        st.counts[f"parse_{done.parse_status}"] += 1
        if existing is not None and existing.paper_id != p.paper_id:
            st.counts["shared_pdf"] += 1
        entry = {"paper_id": p.paper_id, "document_id": did, "title": p.title,
                 "warnings": list(done.warnings)}
        if done.parse_status == "quarantined":
            st.quarantine.append(entry)
        elif done.parse_status == "failed":
            st.parse_failures.append(entry)
        return
    if existing is not None and existing.paper_id != p.paper_id:
        st.counts["shared_pdf"] += 1
    data = path.read_bytes()
    parsed = parse_pdf(data, min_chars_per_page=svc.settings.min_chars_per_page)
    prov = _prov(svc)
    document = Document(document_id=did, paper_id=p.paper_id,
                        sha256=hashlib.sha256(data).hexdigest(), parser=parsed.parser,
                        parser_version=parsed.parser_version,
                        has_full_text=parsed.status == "ok", parse_status=parsed.status,
                        warnings=parsed.warnings, **prov)
    st.counts[f"parse_{parsed.status}"] += 1
    if parsed.status == "quarantined":
        st.quarantine.append({"paper_id": p.paper_id, "document_id": did, "title": p.title,
                              "warnings": parsed.warnings})
    elif parsed.status == "failed":
        st.parse_failures.append({"paper_id": p.paper_id, "document_id": did,
                                  "title": p.title, "warnings": parsed.warnings})
    specs = chunk_document(parsed, max_tokens=svc.settings.chunk_max_tokens,
                           overlap_tokens=svc.settings.chunk_overlap_tokens)
    chunks = [Chunk(chunk_id=chunk_id(did, c.start, c.end, CHUNKER_VERSION), document_id=did,
                    paper_id=p.paper_id, section=c.section, page_start=c.page, page_end=c.page,
                    char_start=c.start, char_end=c.end, text=c.text,
                    chunker_version=CHUNKER_VERSION, **prov) for c in specs]
    with Session(svc.engine) as session, session.begin():
        repository.insert(session, document)  # the first parse of a document keeps its row
        session.execute(pg_insert(DocumentParseRow).values(
            document_id=did, parser_version=parsed.parser_version, parser=parsed.parser,
            parse_status=parsed.status, has_full_text=parsed.status == "ok",
            warnings=parsed.warnings, **prov).on_conflict_do_nothing())
        if parsed.canonical_text:
            session.execute(pg_insert(DocumentTextRow).values(
                document_id=did, text=parsed.canonical_text,
                char_count=len(parsed.canonical_text), page_count=parsed.page_count,
                spans=[[s.start, s.end, s.page, s.section, s.kind] for s in parsed.spans],
                parser=parsed.parser, parser_version=parsed.parser_version, **prov
            ).on_conflict_do_nothing())
        repository.insert_many(session, chunks,
                               extra_values={"parser_version": parsed.parser_version})


def embed_chunks(svc: BuildServices, document_ids: Sequence[str]) -> int:
    if not document_ids:
        return 0
    with Session(svc.engine) as session:
        todo = session.execute(select(ChunkRow.chunk_id, ChunkRow.text).where(
            ChunkRow.document_id.in_(list(document_ids)), ChunkRow.embedding.is_(None),
            ChunkRow.chunker_version == CHUNKER_VERSION,
            ChunkRow.section != CITATION_CONTEXT).order_by(ChunkRow.chunk_id)).all()
    batch = svc.settings.embed_batch_size * 8
    for start in range(0, len(todo), batch):
        part = todo[start:start + batch]
        vectors = svc.embedder.embed([t for _, t in part])
        with Session(svc.engine) as session, session.begin():
            session.execute(update(ChunkRow), [{"chunk_id": cid, "embedding": vec}
                                               for (cid, _), vec in zip(part, vectors,
                                                                        strict=True)])
    return len(todo)


# -- citations (B5, B7) -------------------------------------------------------------------

def _citer_id(citing: ScholarlyPaper) -> str:
    """arXiv-only papers are keyed by their arXiv DOI, as OpenAlex reports them, so the same
    citer gets the same ID from Semantic Scholar (arXiv ID only) and OpenAlex (D-098)."""
    year = citing.published_date.year if citing.published_date else citing.year
    doi = citing.doi or (arxiv_doi(citing.arxiv_id) if citing.arxiv_id else None)
    return paper_id(doi=doi, arxiv_id=citing.arxiv_id, title=citing.title, year=year)


def _context_records(svc: BuildServices, citer_pid: str,
                     record: CitationRecord) -> tuple[Document, dict[str, Any], list[Chunk]]:
    canonical = "\n\n".join(record.contexts)
    raw = canonical.encode("utf-8")
    did = document_id(raw)
    prov = _prov(svc)
    doc = Document(document_id=did, paper_id=citer_pid, sha256=hashlib.sha256(raw).hexdigest(),
                   parser=CONTEXT_PARSER, parser_version="1", has_full_text=False,
                   parse_status="ok", warnings=["citation contexts only, not the full text"],
                   **prov)
    text_row = {"document_id": did, "text": canonical, "char_count": len(canonical),
                "page_count": 0, "spans": [], "parser": CONTEXT_PARSER, "parser_version": "1",
                **prov}
    chunks, offset = [], 0
    for context in record.contexts:
        start, end = offset, offset + len(context)
        chunks.append(Chunk(chunk_id=chunk_id(did, start, end, CONTEXT_CHUNKER),
                            document_id=did, paper_id=citer_pid, section=CITATION_CONTEXT,
                            char_start=start, char_end=end, text=context,
                            chunker_version=CONTEXT_CHUNKER, **prov))
        offset = end + 2
    return doc, text_row, chunks


@dataclass(frozen=True)
class CitedPaper:
    """The identifiers a citation lookup needs, from a CanonicalPaper or a stored record."""

    paper_id: str
    doi: str | None
    arxiv_id: str | None
    s2_id: str | None
    openalex_id: str | None
    available: date | None

    @classmethod
    def of(cls, p: CanonicalPaper | PaperRecord) -> CitedPaper:
        return cls(p.paper_id, p.doi, p.arxiv_id, p.s2_id, p.openalex_id,
                   p.first_version_date or p.published_date)

    @property
    def s2_ref(self) -> str | None:
        return self.s2_id or (f"ARXIV:{self.arxiv_id}" if self.arxiv_id else
                              f"DOI:{self.doi}" if self.doi else None)


def _openalex_records(svc: BuildServices, cited: CitedPaper,
                      limit: int) -> list[CitationRecord]:
    assert cited.openalex_id is not None
    records = []
    for work in svc.openalex.citing_works(cited.openalex_id, limit=limit):
        raw_date = work.published_date.isoformat() if work.published_date else None
        when, source, suspect, note = assess_citing_date(
            raw_date, work.year, cited.available, svc.today,
            exact_source="openalex.publication_date", year_source="openalex.publication_year")
        records.append(CitationRecord(
            citing=work.model_copy(update={"published_date": when, "date_source": source}),
            date_source=source, date_suspect=suspect, date_note=note))
    return records


def _identifiable(c: ScholarlyPaper) -> bool:
    """A paper ID needs a DOI, an arXiv ID, or a title with a year (contracts.ids)."""
    year = c.published_date.year if c.published_date else c.year
    return bool(c.doi or c.arxiv_id or (c.title and year is not None))


def _citation_rows(svc: BuildServices, cited: CitedPaper, records: Sequence[CitationRecord],
                   provider: str) -> tuple[list[Any], list[dict[str, Any]], list[Document],
                                           list[dict[str, Any]], list[Chunk],
                                           list[dict[str, Any]]]:
    papers: list[Any] = []
    metas, texts, edges = [], [], []
    docs: list[Document] = []
    chunks: list[Chunk] = []
    prov = _prov(svc)
    for record in records:
        c = record.citing
        pid = _citer_id(c)
        papers.append(PaperRecord(paper_id=pid, doi=c.doi, arxiv_id=c.arxiv_id, s2_id=c.s2_id,
                                  openalex_id=c.openalex_id, title=c.title or "(untitled)",
                                  authors=c.authors, venue=c.venue,
                                  published_date=c.published_date,
                                  date_source=record.date_source, **prov))
        metas.append({"paper_id": pid, "provider_ids": c.provider_ids,
                      "citation_counts": c.citation_counts,
                      "publication_status": c.publication_status,
                      "date_suspect": record.date_suspect, "date_note": record.date_note,
                      "retraction_sources": [], "oa_locations": [], "abstract": c.abstract,
                      "raw": [{"provider": c.provider, "record": c.raw}], **prov})
        context_doc, context_chunk_ids = None, []
        if record.contexts:
            doc, text_row, ctx_chunks = _context_records(svc, pid, record)
            docs.append(doc)
            texts.append(text_row)
            chunks += ctx_chunks
            context_doc, context_chunk_ids = doc.document_id, [x.chunk_id for x in ctx_chunks]
        edges.append({"cited_paper_id": cited.paper_id, "citing_paper_id": pid,
                      "provider": provider, "citing_date": c.published_date,
                      "date_source": record.date_source, "date_suspect": record.date_suspect,
                      "date_note": record.date_note, "has_contexts": bool(record.contexts),
                      "contexts_available": provider == "semantic_scholar",
                      "contexts": record.contexts, "intents": record.intents,
                      "is_influential": record.is_influential,
                      "context_document_id": context_doc,
                      "context_chunk_ids": context_chunk_ids, **prov})
    return papers, metas, docs, texts, chunks, edges


def _store_citation_rows(svc: BuildServices, papers: list[Any], metas: list[dict[str, Any]],
                         docs: list[Document], texts: list[dict[str, Any]], chunks: list[Chunk],
                         edges: list[dict[str, Any]]) -> None:
    with Session(svc.engine) as session, session.begin():
        repository.insert_many(session, [*papers, *docs])
        repository.insert_many(session, chunks, extra_values={"parser_version": "1"})
        for table, rows in ((PaperMetadataRow, metas), (DocumentTextRow, texts),
                            (CitationEdgeRow, edges)):
            for start in range(0, len(rows), 500):
                session.execute(pg_insert(table).values(rows[start:start + 500])
                                .on_conflict_do_nothing())


def fetch_citations_for(svc: BuildServices, cited: CitedPaper, st: BuildState,
                        source: str = "auto") -> tuple[str | None, int]:
    """Citing papers of one paper: Semantic Scholar when it answers, otherwise OpenAlex's
    cites filter (no contexts). Returns (source used, edges stored)."""
    limit = svc.settings.citations_max_per_paper
    records: list[CitationRecord] | None = None
    used: str | None = None
    if source in ("auto", "semantic_scholar") and cited.s2_ref and \
            st.allowed("semantic_scholar"):
        try:
            records = svc.s2.citations(cited.s2_ref, limit=limit, cited_date=cited.available,
                                       today=svc.today)
            used = "semantic_scholar"
            st.ok("semantic_scholar")
        except HttpError as exc:
            st.failed("semantic_scholar", exc, stage="citations", paper_id=cited.paper_id)
    if records is None and source in ("auto", "openalex") and cited.openalex_id and \
            st.allowed("openalex"):
        try:
            records = _openalex_records(svc, cited, limit)
            used = "openalex"
            st.ok("openalex")
        except HttpError as exc:
            st.failed("openalex", exc, stage="citations", paper_id=cited.paper_id)
    if records is None or used is None:
        return None, 0
    usable = [r for r in records if _identifiable(r.citing)]
    st.counts["citers_unidentifiable"] += len(records) - len(usable)
    rows = _citation_rows(svc, cited, usable, used)
    _store_citation_rows(svc, *rows)
    edges = rows[5]
    st.counts[f"citation_edges_{used}"] += len(edges)
    st.counts["citation_context_chunks"] += len(rows[4])
    st.counts["citation_edges_date_suspect"] += sum(e["date_suspect"] for e in edges)
    return used, len(edges)


def fetch_citations(svc: BuildServices, selected: list[_Selection], st: BuildState) -> None:
    for sel in selected:
        with Session(svc.engine) as session:
            done = session.scalar(select(CitationEdgeRow.citing_paper_id).where(
                CitationEdgeRow.cited_paper_id == sel.paper.paper_id).limit(1))
        if done is not None:
            st.counts["citations_cached_papers"] += 1
            continue
        fetch_citations_for(svc, CitedPaper.of(sel.paper), st)


def backfill_citations(svc: BuildServices, papers: Sequence[CitedPaper],
                       st: BuildState) -> dict[str, Any]:
    """Add Semantic Scholar contexts and intents to stored edges and add missing edges.
    Needs SEMANTIC_SCHOLAR_API_KEY; idempotent; respects the 429 circuit breaker."""
    counts: Counter[str] = Counter()
    if not svc.settings.semantic_scholar_api_key.get_secret_value():
        return {"skipped": "SEMANTIC_SCHOLAR_API_KEY not set"}
    for cited in papers:
        with Session(svc.engine) as session:
            existing = {e.citing_paper_id: e.contexts_available for e in session.scalars(
                select(CitationEdgeRow).where(CitationEdgeRow.cited_paper_id == cited.paper_id))}
        if existing and all(existing.values()):
            counts["papers_already_complete"] += 1
            continue
        if not cited.s2_ref or not st.allowed("semantic_scholar"):
            counts["papers_skipped"] += 1
            continue
        try:
            records = svc.s2.citations(cited.s2_ref,
                                       limit=svc.settings.citations_max_per_paper,
                                       cited_date=cited.available, today=svc.today)
            st.ok("semantic_scholar")
        except HttpError as exc:
            st.failed("semantic_scholar", exc, stage="backfill", paper_id=cited.paper_id)
            counts["papers_failed"] += 1
            continue
        usable = [r for r in records if _identifiable(r.citing)]
        counts["citers_unidentifiable"] += len(records) - len(usable)
        papers_, metas, docs, texts, chunks, edges = _citation_rows(svc, cited, usable,
                                                                    "semantic_scholar")
        new_edges = [e for e in edges if e["citing_paper_id"] not in existing]
        enrich = [e for e in edges if existing.get(e["citing_paper_id"]) is False]
        _store_citation_rows(svc, papers_, metas, docs, texts, chunks, new_edges)
        with Session(svc.engine) as session, session.begin():
            for e in enrich:
                session.execute(update(CitationEdgeRow).where(
                    CitationEdgeRow.cited_paper_id == cited.paper_id,
                    CitationEdgeRow.citing_paper_id == e["citing_paper_id"]).values(
                    contexts_available=True, has_contexts=e["has_contexts"],
                    contexts=e["contexts"], intents=e["intents"],
                    is_influential=e["is_influential"],
                    context_document_id=e["context_document_id"],
                    context_chunk_ids=e["context_chunk_ids"]))
        counts["edges_added"] += len(new_edges)
        counts["edges_enriched"] += len(enrich)
        counts["papers_backfilled"] += 1
    return {"edges_added": 0, "edges_enriched": 0, "papers_already_complete": 0,
            **dict(counts)}


# -- snapshot, BM25, manifest -------------------------------------------------------------

def build_bm25(engine: Engine, snapshot_id: str, snapshots_dir: Path,
               chunker_version: str = CHUNKER_VERSION) -> Path:
    """Rebuild the BM25 token file for a snapshot from Postgres (its chunker version only)."""
    with Session(engine) as session:
        members = select(SnapshotPaperRow.paper_id).where(
            SnapshotPaperRow.snapshot_id == snapshot_id)
        rows = session.execute(select(ChunkRow.chunk_id, ChunkRow.text).where(
            ChunkRow.paper_id.in_(members), ChunkRow.section != CITATION_CONTEXT,
            ChunkRow.chunker_version == chunker_version)
            .order_by(ChunkRow.chunk_id)).all()
    return save_bm25(snapshots_dir / snapshot_id / "bm25.json.gz", snapshot_id,
                     [cid for cid, _ in rows], [bm25_tokens(t) for _, t in rows])


def build_corpus(svc: BuildServices, req: BuildRequest,
                 spec: DomainSpec | None = None) -> dict[str, Any]:
    """`spec` defaults to the domain's entry in domains.yaml; an idea snapshot passes its own."""
    started = utc_now()
    spec = spec or load_domains(svc.settings.domains_file)[req.domain]
    st = BuildState(echo=svc.echo, http=svc.http, hosts=provider_hosts(svc))
    if (not svc.s2.headers and svc.settings.s2_cache_only_without_key
            and isinstance(svc.http, CachedHttp)):
        # Without a key Semantic Scholar answers mostly HTTP 429 and each call burns minutes
        # of backoff, so it is used from the disk cache only (D-132).
        st.disabled.add("semantic_scholar")
        svc.http.offline_hosts.add(st.hosts["semantic_scholar"])
        svc.echo("      Semantic Scholar: no API key, so cached responses only")
    cfg_hash = config_hash(svc.settings.model_copy(update={"profile": svc.profile.name}))

    svc.echo(f"[1/9] Discovery: {len(spec.queries)} queries x "
             f"{req.snapshot_as_of.year - svc.settings.discovery_start_year + 1} yearly slices")
    found = discover(svc, spec, req, st)
    gold = gold_papers(svc, spec, req.gold_dir, st)
    forced_keys = {p.source_key for p in gold}
    canon = dedup(found + gold)
    forced = {c.paper_id for c in canon if any(r.source_key in forced_keys for r in c.records)}
    st.counts["after_dedup"] = len(canon)
    st.counts["forced_gold"] = len(forced)
    svc.echo(f"      {len(found)} candidates ({st.counts['discovered_openalex']} OpenAlex, "
             f"{st.counts['discovered_semantic_scholar']} Semantic Scholar"
             + (f", {st.counts['discovered_arxiv']} arXiv" if "arxiv" in spec.sources else "")
             + f"), {len(canon)} "
             f"after dedup, {len(forced)} gold papers force-included")

    svc.echo("[2/9] Relevance filter and selection")
    selected = select_relevant(svc, spec, canon, forced, req.limit, st)
    st.counts["selected"] = len(selected)
    enrich(svc, selected, st)
    st.counts["retracted"] = sum(s.paper.is_retracted for s in selected)

    with_oa = sum(1 for s in selected if pdf_candidates(s.paper.oa_locations, s.paper.arxiv_id))
    oa_share = with_oa / len(selected) if selected else 0.0
    st.counts["with_oa_pdf_location"] = with_oa
    svc.echo(f"[3/9] Open-access full-text share before download: {with_oa}/{len(selected)} "
             f"= {oa_share:.0%}")
    if oa_share < svc.settings.oa_share_warn_threshold:
        svc.echo(f"      WARNING: open-access share is under "
                 f"{svc.settings.oa_share_warn_threshold:.0%}; consider narrowing the domain "
                 "to arXiv-heavy subtopics (PLAN section 10).")

    svc.echo("[4/9] Storing paper records and provider metadata")
    store_papers(svc, selected)
    dates = resolve_dates(svc.engine, [s.paper.paper_id for s in selected], svc.arxiv,
                          today=svc.today, run_id=svc.run_id)
    st.counts.update({f"dates_{k}": v for k, v in dates["counts"].items()})
    svc.echo(f"      available dates ({RESOLVER_VERSION}): {dates['counts']}")
    svc.echo("[5/9] Fetching open-access PDFs, parsing and chunking")
    if req.fetch_workers > 1:
        fetch_and_parse_concurrent(svc, selected, st, req.fetch_budget_s, req.fetch_workers,
                                   req.fetch_policy or FetchPolicy())
    else:
        fetch_and_parse(svc, selected, st, req.fetch_budget_s)
    with Session(svc.engine) as session:
        ok_docs = list(session.scalars(select(DocumentParseRow.document_id).where(
            DocumentParseRow.document_id.in_(list(st.documents.values())),
            DocumentParseRow.parser_version == PARSER_VERSION,
            DocumentParseRow.parse_status == "ok")))
    svc.echo("[6/9] Embedding chunks")
    st.counts["embedded_now"] = embed_chunks(svc, ok_docs)
    if req.with_citations:
        svc.echo("[7/9] Citing papers and citation contexts (Semantic Scholar)")
        fetch_citations(svc, selected, st)
    else:
        svc.echo("[7/9] Citations skipped (--no-citations)")

    paper_ids = sorted(s.paper.paper_id for s in selected)
    sid = snapshot_id_for(req.domain, req.snapshot_as_of, cfg_hash, paper_ids)
    svc.echo(f"[8/9] Snapshot {sid}: membership and BM25 index")
    with Session(svc.engine) as session, session.begin():
        session.execute(pg_insert(SnapshotPaperRow).values(
            [{"snapshot_id": sid, "paper_id": s.paper.paper_id, "forced": s.forced,
              "relevance": s.relevance} for s in selected]).on_conflict_do_nothing())
    bm25_path = build_bm25(svc.engine, sid, svc.settings.snapshots_dir)

    with Session(svc.engine) as session:
        mine = (ChunkRow.document_id.in_(ok_docs), ChunkRow.chunker_version == CHUNKER_VERSION)
        chunk_count = session.scalar(select(func.count()).select_from(ChunkRow).where(
            *mine)) or 0
        embedded = session.scalar(select(func.count()).select_from(ChunkRow).where(
            *mine, ChunkRow.embedding.is_not(None))) or 0
    st.counts["chunks"] = chunk_count
    st.counts["embedded"] = embedded
    st.counts["openalex_queries_capped_without_key"] = getattr(
        svc.openalex, "truncated_queries", 0)
    parsed_ok = st.counts["parse_ok"]
    manifest: dict[str, Any] = {
        "snapshot_id": sid, "domain": req.domain, "domain_label": spec.label,
        "snapshot_as_of": req.snapshot_as_of.isoformat(), "profile": svc.profile.name,
        "limit": req.limit, "config_hash": cfg_hash, "run_id": svc.run_id,
        "started_at": started.isoformat(), "finished_at": utc_now().isoformat(),
        "seed_queries": spec.queries,
        "years": [svc.settings.discovery_start_year, req.snapshot_as_of.year],
        "embedder": svc.embedder.model_id, "chunker_version": CHUNKER_VERSION,
        "parser_version": PARSER_VERSION, "date_resolver_version": RESOLVER_VERSION,
        "dates_moved_earlier": dates["moved_earlier"],
        "counts": dict(sorted(st.counts.items())),
        "open_access_full_text_share": round(oa_share, 4),
        "parsed_full_text_share": round(parsed_ok / len(selected), 4) if selected else 0.0,
        "gold_missing": st.gold_missing, "quarantine": st.quarantine,
        "parse_failures": st.parse_failures, "pdf_failures": st.pdf_failures,
        "provider_failures": st.provider_failures,
        "providers_disabled_after_429": sorted(st.disabled), "bm25_path": str(bm25_path),
        "semantic_scholar_cache_only": (not svc.s2.headers
                                        and svc.settings.s2_cache_only_without_key),
        "is_mock": svc.is_mock,
    }
    manifest_path = svc.settings.snapshots_dir / sid / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    with Session(svc.engine) as session, session.begin():
        values = {"snapshot_id": sid, "domain": req.domain, "snapshot_as_of": req.snapshot_as_of,
                  "profile": svc.profile.name, "config_hash": cfg_hash,
                  "paper_count": len(selected), "manifest": manifest,
                  "bm25_path": str(bm25_path), **_prov(svc)}
        stmt = pg_insert(SnapshotRow).values(**values)
        session.execute(stmt.on_conflict_do_update(
            index_elements=["snapshot_id"],
            set_={"manifest": stmt.excluded.manifest, "bm25_path": stmt.excluded.bm25_path}))
        repository.save_run_summary(
            session, run_id=svc.run_id, started_at=started, finished_at=utc_now(),
            status="finished",
            summary={"profile": {"name": svc.profile.name},
                     "as_of_date": req.snapshot_as_of.isoformat(), "corpus_snapshot_id": sid,
                     "config_hash": cfg_hash, "model_ids": {"embedder": svc.embedder.model_id},
                     "prompt_versions": {}, "is_mock": svc.is_mock, "kind": "corpus_build",
                     "manifest_path": str(manifest_path)})
    svc.echo(f"[9/9] Manifest written to {manifest_path}")
    return manifest
