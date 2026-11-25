"""Offline Retriever over the synthetic fixture papers (tests and Phase 1 mock runs).

Records it creates are stamped with the run and flagged is_mock. Scores come from the mock
embedder and reranker; the rerank score is word overlap, so `targeted_min_score` is 0.3.
"""

from __future__ import annotations

import hashlib
import math
from datetime import date

from adapters.embedder import Embedder
from adapters.mocks import MockScholarlySource
from adapters.reranker import Reranker
from adapters.scholarly import ScholarlyPaper
from contracts import Chunk, Document, PaperRecord, RetrievalHit
from contracts.ids import chunk_id, document_id, paper_id
from core.provenance import query_id
from engines.common import EngineContext
from engines.e2_corpus.index import section_type
from engines.e2_corpus.retrieval import CitingPaper, CitingSet, RetrievedSet, SearchFilters

ENGINE = "e2_corpus"
VERSION = "0.2.0-mock"
CHUNKER_VERSION = "fixture-sections-0.1"


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class MockRetriever:
    is_mock = True
    targeted_min_score: float | None = 0.3

    def __init__(self, source: MockScholarlySource, embedder: Embedder,
                 reranker: Reranker) -> None:
        self.source = source
        self.embedder = embedder
        self.reranker = reranker
        self.snapshot_id = source.snapshot_id()
        self._records: dict[str, tuple[PaperRecord, Document, list[Chunk]]] = {}
        self._emitted: set[str] = set()
        self._by_pid: dict[str, ScholarlyPaper] = {}
        self._texts: dict[str, str] = {}

    def paper_chunks(self, paper_id: str) -> list[Chunk]:
        return list(self._records[paper_id][2]) if paper_id in self._records else []

    def canonical_text(self, document_id: str) -> str | None:
        return self._texts.get(document_id)

    def _paper_id(self, sp: ScholarlyPaper) -> str:
        year = sp.published_date.year if sp.published_date else None
        return paper_id(doi=sp.doi, arxiv_id=sp.arxiv_id, title=sp.title, year=year)

    def _ingest(self, ctx: EngineContext, sp: ScholarlyPaper) -> str:
        pid = self._paper_id(sp)
        if pid in self._records:
            return pid
        self._by_pid[pid] = sp
        prov = ctx.prov(ENGINE, VERSION)
        sections = self.source.fetch_full_text(sp) or []
        text = "\n\n".join(s.text for s in sections)
        raw = text.encode("utf-8")
        did = document_id(raw)
        self._texts[did] = text
        paper = PaperRecord(paper_id=pid, doi=sp.doi, arxiv_id=sp.arxiv_id, title=sp.title,
                            authors=sp.authors, venue=sp.venue, published_date=sp.published_date,
                            date_source=sp.date_source, **prov)
        doc = Document(document_id=did, paper_id=pid, sha256=hashlib.sha256(raw).hexdigest(),
                       parser="fixture-text", parser_version="0.1",
                       has_full_text=any(s.name.lower() != "abstract" for s in sections),
                       parse_status="ok", warnings=["fixture text, not a parsed PDF"], **prov)
        chunks, offset = [], 0
        for s in sections:
            start, end = offset, offset + len(s.text)
            chunks.append(Chunk(chunk_id=chunk_id(did, start, end, CHUNKER_VERSION),
                                document_id=did, paper_id=pid, section=s.name, char_start=start,
                                char_end=end, text=s.text, chunker_version=CHUNKER_VERSION,
                                **prov))
            offset = end + 2
        self._records[pid] = (paper, doc, chunks)
        return pid

    def _collect(self, pids: list[str], out: RetrievedSet) -> None:
        for pid in pids:
            paper, doc, chunks = self._records[pid]
            out.papers[pid] = paper
            out.documents[doc.document_id] = doc
            out.chunks.update({c.chunk_id: c for c in chunks})
            if pid not in self._emitted:
                self._emitted.add(pid)
                out.created += [paper, doc, *chunks]

    def search(self, ctx: EngineContext, query: str, filters: SearchFilters, *,
               round_: int = 0, top_k: int | None = None,
               query_key: str | None = None) -> RetrievedSet:
        as_of = filters.as_of or ctx.as_of
        papers = self.source.search(query, until=as_of, limit=10_000, domain=filters.domain)
        pids = [self._ingest(ctx, sp) for sp in papers]
        candidates: list[Chunk] = []
        for pid in pids:
            if pid in filters.exclude_paper_ids or (filters.paper_ids is not None
                                                     and pid not in filters.paper_ids):
                continue
            for chunk in self._records[pid][2]:
                kind = section_type(chunk.section)
                if kind in filters.exclude_section_types or (
                        filters.section_types is not None and kind not in filters.section_types):
                    continue
                candidates.append(chunk)
        if not candidates:
            return RetrievedSet()
        query_vec, *vecs = self.embedder.embed([query, *(c.text for c in candidates)])
        rerank = self.reranker.score(query, [c.text for c in candidates])
        ranked = sorted(zip(candidates, vecs, rerank, strict=True),
                        key=lambda t: (-t[2], t[0].chunk_id))
        if filters.min_rerank_score is not None:
            ranked = [t for t in ranked if t[2] >= filters.min_rerank_score]
        ranked = ranked[:top_k or ctx.profile.return_top_k]
        qid = query_id(ctx.run_id, round_, query_key or query)
        prov = ctx.prov(ENGINE, VERSION)
        hits = [RetrievalHit(chunk_id=c.chunk_id, paper_id=c.paper_id, channel="hybrid",
                             dense=_cosine(query_vec, v), rrf_rank=rank, rerank_score=score,
                             query_id=qid, **prov)
                for rank, (c, v, score) in enumerate(ranked, start=1)]
        out = RetrievedSet(hits=hits)
        self._collect(list(dict.fromkeys(h.paper_id for h in hits)), out)
        out.created += hits
        return out

    def citing(self, ctx: EngineContext, paper_id: str, as_of: date, *,
               include_suspect: bool = False) -> CitingSet:
        source = self._by_pid.get(paper_id)
        out = CitingSet()
        if source is None:
            return out
        citers = self.source.citing_papers(source.source_key, until=as_of, limit=10_000)
        pids = [self._ingest(ctx, sp) for sp in citers]
        self._collect(pids, out)
        for pid, sp in zip(pids, citers, strict=True):
            out.citers.append(CitingPaper(self._records[pid][0], sp.date_source, False, [], [],
                                          [], False))
        return out
