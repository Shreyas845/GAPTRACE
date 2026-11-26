"""Hybrid retrieval over a corpus snapshot (Phase 2 G, Addendum 2 B9).

search(): BM25 and dense (pgvector cosine) candidates restricted by the filters, fused with
RRF, the top `rerank_top_k` reranked by the cross-encoder, the top `return_top_k` returned
as RetrievalHit objects. citing(): stored Semantic Scholar citers of a paper on or before
an as-of date, contexts first. Both read only Postgres and the derived BM25 file.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Protocol

from sqlalchemy import Engine, bindparam, select, text
from sqlalchemy.orm import Session

from adapters.embedder import Embedder
from adapters.reranker import Reranker
from contracts import BaseContract, Chunk, Document, PaperRecord, RetrievalHit
from core.db import repository
from core.db.models import (
    ChunkRow,
    CitationEdgeRow,
    DocumentTextRow,
    PaperAvailableDateRow,
    PaperMetadataRow,
    PaperRecordRow,
    PaperRoleRow,
    SnapshotPaperRow,
    SnapshotRow,
)
from core.provenance import query_id
from engines.common import EngineContext
from engines.e2_corpus.index import CITATION_CONTEXT, Bm25Index, load_bm25, rrf_fuse, section_type

ENGINE = "e2_corpus"
VERSION = "0.2.0"


@dataclass(frozen=True)
class SearchFilters:
    as_of: date | None = None
    include_undated: bool = False
    include_date_suspect: bool = False
    section_types: frozenset[str] | None = None
    exclude_section_types: frozenset[str] = frozenset({CITATION_CONTEXT})
    paper_ids: frozenset[str] | None = None
    exclude_paper_ids: frozenset[str] = frozenset()
    roles: frozenset[str] | None = None
    publication_status: frozenset[str] | None = None
    domain: str | None = None
    min_rerank_score: float | None = None


@dataclass
class RetrievedSet:
    hits: list[RetrievalHit] = field(default_factory=list)
    papers: dict[str, PaperRecord] = field(default_factory=dict)
    documents: dict[str, Document] = field(default_factory=dict)
    chunks: dict[str, Chunk] = field(default_factory=dict)
    created: list[BaseContract] = field(default_factory=list)


@dataclass
class CitingPaper:
    paper: PaperRecord
    date_source: str | None
    date_suspect: bool
    contexts: list[str]
    context_chunk_ids: list[str]
    intents: list[str]
    is_influential: bool


@dataclass
class CitingSet(RetrievedSet):
    citers: list[CitingPaper] = field(default_factory=list)


class Retriever(Protocol):
    is_mock: bool
    snapshot_id: str
    targeted_min_score: float | None

    def search(self, ctx: EngineContext, query: str, filters: SearchFilters, *,
               round_: int = 0, top_k: int | None = None,
               query_key: str | None = None) -> RetrievedSet: ...

    def citing(self, ctx: EngineContext, paper_id: str, as_of: date, *,
               include_suspect: bool = False) -> CitingSet: ...

    def paper_chunks(self, paper_id: str) -> list[Chunk]:
        """All indexed chunks of a paper, in document order."""
        ...

    def canonical_text(self, document_id: str) -> str | None:
        """The canonical text the paper's chunk offsets index (C3 quote checks)."""
        ...


def available_date(paper: PaperRecord | Any) -> date | None:
    """The as-of filter uses the earliest public version (D-077)."""
    return paper.first_version_date or paper.published_date


@dataclass(frozen=True)
class _ChunkMeta:
    paper_id: str
    section_type: str


@dataclass(frozen=True)
class _PaperMeta:
    available: date | None
    date_suspect: bool
    publication_status: str | None


def latest_snapshot(engine: Engine, domain: str) -> str | None:
    with Session(engine) as session:
        return session.scalar(select(SnapshotRow.snapshot_id).where(SnapshotRow.domain == domain)
                              .order_by(SnapshotRow.created_at.desc()).limit(1))


class SnapshotRetriever:
    is_mock = False

    def __init__(self, engine: Engine, snapshot_id: str, embedder: Embedder, reranker: Reranker,
                 *, query_instruction: str = "", targeted_min_score: float | None = 0.0,
                 bm25_path: Path | None = None) -> None:
        self.engine = engine
        self.snapshot_id = snapshot_id
        self.embedder = embedder
        self.reranker = reranker
        self.query_instruction = query_instruction
        self.targeted_min_score = targeted_min_score
        self._texts: dict[str, str | None] = {}
        with Session(engine) as session:
            snapshot = session.get(SnapshotRow, snapshot_id)
            if snapshot is None:
                raise ValueError(f"Unknown snapshot {snapshot_id}")
            self.domain = snapshot.domain
            self.chunker_version: str | None = (snapshot.manifest or {}).get("chunker_version")
            members = select(SnapshotPaperRow.paper_id).where(
                SnapshotPaperRow.snapshot_id == snapshot_id)
            chunk_query = select(ChunkRow.chunk_id, ChunkRow.paper_id, ChunkRow.section).where(
                ChunkRow.paper_id.in_(members))
            if self.chunker_version:  # a snapshot reads only the parse it was built from
                chunk_query = chunk_query.where(ChunkRow.chunker_version == self.chunker_version)
            self.chunks: dict[str, _ChunkMeta] = {
                cid: _ChunkMeta(pid, section_type(section))
                for cid, pid, section in session.execute(chunk_query)}
            meta = {pid: (suspect, status) for pid, suspect, status in session.execute(
                select(PaperMetadataRow.paper_id, PaperMetadataRow.date_suspect,
                       PaperMetadataRow.publication_status)
                .where(PaperMetadataRow.paper_id.in_(members)))}
            # Snapshots built with a date resolver filter by its available_date (D2); older
            # snapshots keep the dates they were built with.
            self.date_resolver_version: str | None = (snapshot.manifest or {}).get(
                "date_resolver_version")
            resolved: dict[str, tuple[date | None, bool]] = {}
            if self.date_resolver_version:
                resolved = {pid: (value, suspect) for pid, value, suspect in session.execute(
                    select(PaperAvailableDateRow.paper_id,
                           PaperAvailableDateRow.available_date,
                           PaperAvailableDateRow.date_suspect).where(
                        PaperAvailableDateRow.paper_id.in_(members),
                        PaperAvailableDateRow.resolver_version == self.date_resolver_version))}
            self.papers: dict[str, _PaperMeta] = {}
            for pid, first, published in session.execute(
                    select(PaperRecordRow.paper_id, PaperRecordRow.first_version_date,
                           PaperRecordRow.published_date)
                    .where(PaperRecordRow.paper_id.in_(members))):
                suspect, status = meta.get(pid, (False, None))
                available = first or published
                if pid in resolved:
                    available, suspect = resolved[pid]
                self.papers[pid] = _PaperMeta(available, suspect, status)
            path = bm25_path or (Path(snapshot.bm25_path) if snapshot.bm25_path else None)
        if path is None or not path.exists():
            raise FileNotFoundError(f"BM25 index for {snapshot_id} is missing; rebuild it "
                                    "with: uv run gaptrace build-corpus (stages are idempotent)")
        self.bm25: Bm25Index = load_bm25(path)

    # -- filtering -------------------------------------------------------------------------

    def _role_papers(self, ctx: EngineContext, roles: frozenset[str]) -> set[str]:
        with Session(self.engine) as session:
            return set(session.scalars(select(PaperRoleRow.paper_id).where(
                PaperRoleRow.run_id == ctx.run_id, PaperRoleRow.role.in_(roles))))

    def _allowed(self, ctx: EngineContext, f: SearchFilters) -> set[str]:
        role_papers = self._role_papers(ctx, f.roles) if f.roles else None
        allowed = set()
        for cid, meta in self.chunks.items():
            paper = self.papers.get(meta.paper_id)
            if paper is None:
                continue
            if f.as_of is not None:
                if paper.available is None and not f.include_undated:
                    continue
                if paper.available is not None and paper.available > f.as_of:
                    continue
            if paper.date_suspect and not f.include_date_suspect:
                continue
            if f.section_types is not None and meta.section_type not in f.section_types:
                continue
            if meta.section_type in f.exclude_section_types:
                continue
            if f.paper_ids is not None and meta.paper_id not in f.paper_ids:
                continue
            if meta.paper_id in f.exclude_paper_ids:
                continue
            if role_papers is not None and meta.paper_id not in role_papers:
                continue
            if f.publication_status is not None and \
                    paper.publication_status not in f.publication_status:
                continue
            allowed.add(cid)
        return allowed

    # -- search ----------------------------------------------------------------------------

    def _dense(self, query_vec: list[float], allowed: set[str],
               limit: int) -> list[tuple[str, float]]:
        stmt = text(
            "SELECT chunk_id, 1 - (embedding <=> CAST(:q AS vector)) AS sim FROM chunks "
            "WHERE embedding IS NOT NULL AND chunk_id IN :ids "
            "ORDER BY embedding <=> CAST(:q AS vector) LIMIT :n"
        ).bindparams(bindparam("ids", expanding=True))
        with self.engine.connect() as conn:
            conn.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
            rows = conn.execute(stmt, {"q": "[" + ",".join(f"{x:.7f}" for x in query_vec) + "]",
                                       "ids": sorted(allowed), "n": limit}).all()
        return [(cid, float(sim)) for cid, sim in rows]

    def search(self, ctx: EngineContext, query: str, filters: SearchFilters, *,
               round_: int = 0, top_k: int | None = None,
               query_key: str | None = None) -> RetrievedSet:
        allowed = self._allowed(ctx, filters)
        if not allowed:
            return RetrievedSet()
        candidates = ctx.profile.retrieval_candidates
        scores = self.bm25.scores(query)
        lexical = sorted(((cid, s) for cid, s in zip(self.bm25.chunk_ids, scores, strict=True)
                          if cid in allowed and s > 0), key=lambda t: (-t[1], t[0]))[:candidates]
        query_vec = self.embedder.embed([self.query_instruction + query])[0]
        dense = self._dense(query_vec, allowed, candidates)
        fused = rrf_fuse([[c for c, _ in lexical], [c for c, _ in dense]])
        fused = fused[:ctx.profile.rerank_top_k]
        if not fused:
            return RetrievedSet()
        fused_ids = [cid for cid, _ in fused]
        with Session(self.engine) as session:
            chunks = {c.chunk_id: c for c in repository.load_in(session, Chunk, "chunk_id",
                                                                 fused_ids)}
        rerank = self.reranker.score(query, [chunks[cid].text for cid in fused_ids])
        bm25_by_id, dense_by_id = dict(lexical), dict(dense)
        ranked = sorted(zip(fused_ids, rerank, range(1, len(fused_ids) + 1), strict=True),
                        key=lambda t: (-t[1], t[2]))
        if filters.min_rerank_score is not None:
            ranked = [t for t in ranked if t[1] >= filters.min_rerank_score]
        ranked = ranked[:top_k or ctx.profile.return_top_k]
        qid = query_id(ctx.run_id, round_, query_key or query)
        prov = ctx.prov(ENGINE, VERSION)
        hits = [RetrievalHit(chunk_id=cid, paper_id=chunks[cid].paper_id, channel="hybrid",
                             bm25=bm25_by_id.get(cid), dense=dense_by_id.get(cid),
                             rrf_rank=rrf_rank, rerank_score=score, query_id=qid, **prov)
                for cid, score, rrf_rank in ranked]
        return self._with_records(hits, [chunks[h.chunk_id] for h in hits])

    def paper_chunks(self, paper_id: str) -> list[Chunk]:
        ids = [cid for cid, meta in self.chunks.items() if meta.paper_id == paper_id]
        with Session(self.engine) as session:
            chunks = repository.load_in(session, Chunk, "chunk_id", ids)
        return sorted(chunks, key=lambda c: (c.document_id, c.char_start))

    def paper(self, paper_id: str) -> PaperRecord:
        with Session(self.engine) as session:
            found = repository.load_in(session, PaperRecord, "paper_id", [paper_id])
        if not found:
            raise KeyError(paper_id)
        return found[0]

    def canonical_text(self, document_id: str) -> str | None:
        if document_id not in self._texts:
            with Session(self.engine) as session:
                version = session.scalar(select(ChunkRow.parser_version).where(
                    ChunkRow.document_id == document_id,
                    *([ChunkRow.chunker_version == self.chunker_version]
                      if self.chunker_version else [])).limit(1))
                self._texts[document_id] = session.scalar(select(DocumentTextRow.text).where(
                    DocumentTextRow.document_id == document_id,
                    DocumentTextRow.parser_version == version)) if version else None
        return self._texts[document_id]

    def _with_records(self, hits: list[RetrievalHit], chunks: Iterable[Chunk]) -> RetrievedSet:
        chunk_map = {c.chunk_id: c for c in chunks}
        with Session(self.engine) as session:
            papers = repository.load_in(session, PaperRecord, "paper_id",
                                        {c.paper_id for c in chunk_map.values()})
            documents = repository.load_in(session, Document, "document_id",
                                           {c.document_id for c in chunk_map.values()})
        return RetrievedSet(hits=hits, papers={p.paper_id: p for p in papers},
                            documents={d.document_id: d for d in documents}, chunks=chunk_map,
                            created=list(hits))

    # -- citations -------------------------------------------------------------------------

    def citing(self, ctx: EngineContext, paper_id: str, as_of: date, *,
               include_suspect: bool = False) -> CitingSet:
        with Session(self.engine) as session:
            query = select(CitationEdgeRow).where(CitationEdgeRow.cited_paper_id == paper_id,
                                                  CitationEdgeRow.citing_date.is_not(None),
                                                  CitationEdgeRow.citing_date <= as_of)
            if not include_suspect:
                query = query.where(CitationEdgeRow.date_suspect.is_(False))
            edges = session.scalars(query.order_by(CitationEdgeRow.has_contexts.desc(),
                                                   CitationEdgeRow.citing_date.desc(),
                                                   CitationEdgeRow.citing_paper_id)).all()
            papers = {p.paper_id: p for p in repository.load_in(
                session, PaperRecord, "paper_id", [e.citing_paper_id for e in edges])}
            chunk_ids = [cid for e in edges for cid in e.context_chunk_ids]
            chunks = repository.load_in(session, Chunk, "chunk_id", chunk_ids)
            documents = repository.load_in(session, Document, "document_id",
                                           {c.document_id for c in chunks})
            citers = [CitingPaper(papers[e.citing_paper_id], e.date_source, e.date_suspect,
                                  list(e.contexts), list(e.context_chunk_ids), list(e.intents),
                                  e.is_influential)
                      for e in edges if e.citing_paper_id in papers]
        return CitingSet(papers=papers, documents={d.document_id: d for d in documents},
                         chunks={c.chunk_id: c for c in chunks}, citers=citers)


def search_papers_in_order(hits: Sequence[RetrievalHit]) -> list[str]:
    """Distinct paper IDs in hit order."""
    return list(dict.fromkeys(h.paper_id for h in hits))
