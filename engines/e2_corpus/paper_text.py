"""Chunks and canonical text of single papers straight from the store, and ingestion of one
paper that is in no snapshot (Phase 4B: dev gap rows whose source paper was never in a
domain snapshot)."""

from __future__ import annotations

from sqlalchemy import Engine, or_, select
from sqlalchemy.orm import Session

from adapters.http_client import HttpError
from adapters.scholarly import ScholarlyPaper
from contracts import Chunk, PaperRecord
from core.db import repository
from core.db.models import ChunkRow, DocumentTextRow, PaperRecordRow
from engines.e2_corpus.build import (
    BuildServices,
    BuildState,
    _Selection,
    embed_chunks,
    fetch_and_parse,
    provider_hosts,
    store_papers,
)
from engines.e2_corpus.chunking import CHUNKER_VERSION
from engines.e2_corpus.date_store import resolve_dates
from engines.e2_corpus.dedup import dedup


class DbPaperText:
    """paper_chunks / canonical_text for any stored paper, using the current chunker."""

    def __init__(self, engine: Engine, chunker_version: str = CHUNKER_VERSION) -> None:
        self.engine = engine
        self.chunker_version = chunker_version
        self._texts: dict[str, str | None] = {}

    def paper_chunks(self, paper_id: str) -> list[Chunk]:
        with Session(self.engine) as session:
            ids = list(session.scalars(select(ChunkRow.chunk_id).where(
                ChunkRow.paper_id == paper_id, ChunkRow.chunker_version == self.chunker_version,
                ChunkRow.section != "citation_context")))
            chunks = repository.load_in(session, Chunk, "chunk_id", ids)
        return sorted(chunks, key=lambda c: (c.document_id, c.char_start))

    def canonical_text(self, document_id: str) -> str | None:
        if document_id not in self._texts:
            with Session(self.engine) as session:
                version = session.scalar(select(ChunkRow.parser_version).where(
                    ChunkRow.document_id == document_id,
                    ChunkRow.chunker_version == self.chunker_version).limit(1))
                self._texts[document_id] = session.scalar(select(DocumentTextRow.text).where(
                    DocumentTextRow.document_id == document_id,
                    DocumentTextRow.parser_version == version)) if version else None
        return self._texts[document_id]

    def full_text(self, paper_id: str) -> str:
        docs = dict.fromkeys(c.document_id for c in self.paper_chunks(paper_id))
        return "\n".join(t for d in docs if (t := self.canonical_text(d)))


def stored_paper(engine: Engine, kind: str, value: str) -> PaperRecord | None:
    """A stored paper record by arXiv ID or DOI."""
    cond = (or_(PaperRecordRow.arxiv_id == value,
                PaperRecordRow.doi == f"10.48550/arxiv.{value.lower()}")
            if kind == "arxiv" else PaperRecordRow.doi == value.lower())
    with Session(engine) as session:
        pid = session.scalar(select(PaperRecordRow.paper_id).where(cond).limit(1))
        return repository.load_in(session, PaperRecord, "paper_id", [pid])[0] if pid else None


def ingest_paper(svc: BuildServices, kind: str, value: str) -> PaperRecord | None:
    """Look one paper up (OpenAlex, then Semantic Scholar), store it, resolve its date,
    fetch and parse its open-access PDF and embed the chunks. Idempotent."""
    st = BuildState(echo=svc.echo, http=svc.http, hosts=provider_hosts(svc))
    found: list[ScholarlyPaper] = []
    doi = f"10.48550/arxiv.{value}" if kind == "arxiv" else value
    try:
        work = svc.openalex.work_by_doi(doi)
        if work is not None:
            found.append(work)
    except HttpError as exc:
        st.failed("openalex", exc, stage="ingest")
    if not found and st.allowed("semantic_scholar"):
        key = f"ARXIV:{value}" if kind == "arxiv" else f"DOI:{value}"
        try:
            paper = svc.s2.batch([key])[0]
            if paper is not None:
                found.append(paper)
        except HttpError as exc:
            st.failed("semantic_scholar", exc, stage="ingest")
    if kind == "arxiv" and svc.arxiv is not None:
        try:
            found += list(svc.arxiv.by_ids([value]).values())
        except HttpError as exc:
            st.failed("arxiv", exc, stage="ingest")
    if not found:
        return None
    canon = dedup(found)
    selection = [_Selection(c, True, None) for c in canon[:1]]
    store_papers(svc, selection)
    resolve_dates(svc.engine, [s.paper.paper_id for s in selection], svc.arxiv,
                  today=svc.today, run_id=svc.run_id)
    fetch_and_parse(svc, selection, st)
    embed_chunks(svc, list(st.documents.values()))
    return stored_paper(svc.engine, kind, value)
