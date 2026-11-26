"""Offline corpus build end to end: synthetic API fixtures, generated PDFs, mock models."""

import dataclasses
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import Engine, create_engine, func, select
from sqlalchemy.orm import Session

from adapters.http_client import CachedHttp
from adapters.mocks import MockEmbedder, MockReranker
from adapters.scholarly.crossref import CrossrefClient
from adapters.scholarly.openalex import OpenAlexClient
from adapters.scholarly.semantic_scholar import SemanticScholarClient
from contracts import IdeaProfile
from contracts.ids import paper_id
from core.config import PROFILES, Settings
from core.db.models import (
    ChunkRow,
    CitationEdgeRow,
    DocumentParseRow,
    DocumentTextRow,
    PaperRecordRow,
    PdfAcquisitionRow,
    SnapshotPaperRow,
)
from engines.common import EngineContext
from engines.e2_corpus import discover
from engines.e2_corpus.build import (
    BuildRequest,
    BuildServices,
    BuildState,
    build_bm25,
    build_corpus,
)
from engines.e2_corpus.index import load_bm25
from engines.e2_corpus.retrieval import SearchFilters, SnapshotRetriever
from eval.gold_loaders import GAP_COLUMNS, IDEA_COLUMNS, load_gap_rows
from eval.retrieval_eval import evaluate_rows, recall_summary
from tests.fakes.pdfs import make_bad_pdf, make_paper_pdf
from tests.fakes.scholarly_api import FakeScholarlyApi

pytestmark = pytest.mark.db

TODAY = date(2026, 11, 23)
AS_OF = date(2021, 12, 31)
W1 = paper_id(doi="10.48550/arxiv.2005.00001")
W2 = paper_id(doi="10.0000/fixture.journal.002")
W4 = paper_id(doi="10.48550/arxiv.2109.00004")
GOLD_ROW = ('TG1,Tester,nlp,arXiv:2005.00001,2020,"Readers process every retrieved passage at '
            'full length.",4 Limitations,EXPLICIT,arXiv:2109.00004,20-09-2021,Shows it.,'
            'PARTIALLY_ADDRESSED,2,synthetic test row')
IDEA_ROW = ('TI1,Tester,nlp,"Compress passages before reading. Keep accuracy close. Test it on '
            'question answering.",ANTICIPATED,arXiv:2103.00002,,synthetic test idea')
W2_PREPRINT = paper_id(doi="10.48550/arxiv.2103.00002")  # arXiv-only: keyed by arXiv DOI


@dataclass
class Built:
    manifest: dict[str, Any]
    api: FakeScholarlyApi
    svc: BuildServices
    request: BuildRequest
    engine: Engine


def pdfs() -> dict[str, bytes]:
    return {
        "https://arxiv.org/pdf/2005.00001": make_paper_pdf(
            title="Fixture Study of Retrieval Augmented Readers"),
        "https://arxiv.org/pdf/2109.00004": make_paper_pdf(
            title="Fixture Retrieval Augmented Generation With Long Contexts"),
        "https://arxiv.org/pdf/2103.00002": make_paper_pdf(
            title="Fixture Compression of Retrieved Passages"),
        "https://publisher.example.org/fixture-002.pdf": make_bad_pdf(),
    }


@pytest.fixture(scope="module")
def built(pg_url: str, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Built]:
    root = tmp_path_factory.mktemp("corpus")
    (root / "domains.yaml").write_text(
        "domains:\n  nlp:\n    label: test\n    queries:\n      - retrieval readers\n",
        encoding="utf-8")
    gold = root / "gold" / "dev"
    gold.mkdir(parents=True)
    (gold / "gaprows_tester.csv").write_text(",".join(GAP_COLUMNS) + "\n" + GOLD_ROW + "\n",
                                             encoding="utf-8")
    (gold / "ideas_tester.csv").write_text(",".join(IDEA_COLUMNS) + "\n" + IDEA_ROW + "\n",
                                           encoding="utf-8")
    settings = Settings(_env_file=None, discovery_start_year=2020, relevance_min_score=-1.0,
                        snapshots_dir=root / "snapshots", pdfs_dir=root / "pdfs",
                        cache_dir=root / "cache", domains_file=root / "domains.yaml",
                        gold_dev_dir=gold,
                        s2_cache_only_without_key=False)  # the fake S2 does not throttle
    api = FakeScholarlyApi(pdfs=pdfs())
    http = CachedHttp(root / "cache" / "http", client=api.client(), sleep=lambda s: None)
    engine = create_engine(pg_url)
    svc = BuildServices(settings=settings, profile=PROFILES["fast"], engine=engine,
                        openalex=OpenAlexClient(http), s2=SemanticScholarClient(http),
                        crossref=CrossrefClient(http), http=http,
                        embedder=MockEmbedder(dim=768), echo=lambda line: None, today=TODAY,
                        run_id="R-01TESTCORPUSBUILD000000000", is_mock=True)
    request = BuildRequest("nlp", AS_OF, limit=10, with_citations=True, gold_dir=gold)
    yield Built(build_corpus(svc, request), api, svc, request, engine)
    engine.dispose()


def retriever(b: Built) -> SnapshotRetriever:
    return SnapshotRetriever(b.engine, b.manifest["snapshot_id"], MockEmbedder(dim=768),
                             MockReranker(), targeted_min_score=0.3)


def ctx(b: Built, as_of: date = AS_OF) -> EngineContext:
    return EngineContext(run_id="R-01TESTSEARCH0000000000000", as_of=as_of, is_mock=True,
                         profile=PROFILES["fast"], corpus_snapshot_id=b.manifest["snapshot_id"])


def test_manifest_counts_and_shares(built: Built) -> None:
    m = built.manifest
    counts = m["counts"]
    assert m["snapshot_id"].startswith("S-") and len(m["snapshot_id"]) == 18
    assert counts["forced_gold"] == 2 and m["gold_missing"] == []  # no closing paper (D1)
    assert counts["discovered_openalex"] == 4 and counts["discovered_semantic_scholar"] == 3
    assert counts["selected"] == counts["after_dedup"] == 6
    assert counts["pdf_fetched"] == 4 and counts["no_oa_location"] == 2
    assert counts["parse_ok"] == 3 and counts["parse_quarantined"] == 1
    assert counts["retracted"] == 1
    assert [q["paper_id"] for q in m["quarantine"]] == [W2]
    assert m["open_access_full_text_share"] == pytest.approx(4 / 6, abs=1e-3)
    assert m["parsed_full_text_share"] == pytest.approx(3 / 6, abs=1e-3)
    assert counts["chunks"] > 0 and counts["embedded"] == counts["chunks"]
    assert Path(m["bm25_path"]).exists()


def test_every_chunk_resolves_to_its_canonical_text(built: Built) -> None:
    with Session(built.engine) as session:
        rows = session.execute(
            select(ChunkRow.text, ChunkRow.char_start, ChunkRow.char_end, DocumentTextRow.text)
            .join(DocumentTextRow, (DocumentTextRow.document_id == ChunkRow.document_id)
                  & (DocumentTextRow.parser_version == ChunkRow.parser_version))
            .where(ChunkRow.run_id == built.svc.run_id)).all()
    assert rows
    assert all(canonical[start:end] == text for text, start, end, canonical in rows)


def test_a_new_parser_version_reparses_beside_the_old_parse(
        built: Built, monkeypatch: pytest.MonkeyPatch) -> None:
    """A parser upgrade adds a parse, a canonical text and chunks beside the old ones."""
    from engines.e2_corpus import build as build_module

    with Session(built.engine) as session:
        doc_id, path = session.execute(
            select(PdfAcquisitionRow.document_id, PdfAcquisitionRow.file_path).where(
                PdfAcquisitionRow.paper_id == W1, PdfAcquisitionRow.status == "ok")).one()
        old_text = session.scalars(select(DocumentTextRow.text).where(
            DocumentTextRow.document_id == doc_id)).one()
    real_parse = build_module.parse_pdf

    def parse_as_new_version(data: bytes, **kwargs: Any) -> Any:
        return dataclasses.replace(real_parse(data, **kwargs), parser_version="9.9-test")

    monkeypatch.setattr(build_module, "parse_pdf", parse_as_new_version)
    monkeypatch.setattr(build_module, "PARSER_VERSION", "9.9-test")
    monkeypatch.setattr(build_module, "CHUNKER_VERSION", "sections-0.2/p9.9-test")
    paper = SimpleNamespace(paper_id=W1, title="Fixture")
    build_module._parse_one(built.svc, paper, doc_id, Path(path),  # type: ignore[arg-type]
                            BuildState(echo=lambda line: None))
    with Session(built.engine) as session:
        texts = dict(session.execute(select(DocumentTextRow.parser_version, DocumentTextRow.text)
                                     .where(DocumentTextRow.document_id == doc_id)).all())
        parses = session.scalars(select(DocumentParseRow.parser_version).where(
            DocumentParseRow.document_id == doc_id)).all()
        new_chunks = session.scalar(select(func.count()).select_from(ChunkRow).where(
            ChunkRow.document_id == doc_id, ChunkRow.parser_version == "9.9-test"))
    assert len(texts) == 2 and "9.9-test" in texts and old_text in texts.values()
    assert "9.9-test" in parses and new_chunks


def test_rerun_is_idempotent_and_does_not_refetch(built: Built) -> None:
    pdf_hits = built.api.hits("arxiv.org") + built.api.hits("publisher.example.org")
    with Session(built.engine) as session:
        before = session.scalar(select(func.count()).select_from(ChunkRow))
    again = build_corpus(built.svc, built.request)
    with Session(built.engine) as session:
        after = session.scalar(select(func.count()).select_from(ChunkRow))
    assert again["snapshot_id"] == built.manifest["snapshot_id"]
    assert after == before
    assert again["counts"]["parse_quarantined"] == len(again["quarantine"]) == 1
    assert built.api.hits("arxiv.org") + built.api.hits("publisher.example.org") == pdf_hits


def test_bm25_rebuilds_identically_from_postgres(built: Built, tmp_path: Path) -> None:
    original = load_bm25(Path(built.manifest["bm25_path"]))
    rebuilt = load_bm25(build_bm25(built.engine, built.manifest["snapshot_id"], tmp_path))
    assert rebuilt.chunk_ids == original.chunk_ids and rebuilt.chunk_ids


def test_citations_store_contexts_and_flag_dates(built: Built) -> None:
    with Session(built.engine) as session:
        edges = session.scalars(select(CitationEdgeRow).where(
            CitationEdgeRow.cited_paper_id == W1)).all()
        context_chunks = session.scalars(select(ChunkRow).where(
            ChunkRow.section == "citation_context")).all()
    assert len(edges) == 5
    assert sum(e.date_suspect for e in edges) == 2
    with_contexts = [e for e in edges if e.has_contexts]
    assert all(e.context_chunk_ids and e.context_document_id for e in with_contexts)
    assert {c.text for c in context_chunks} >= {"We build on the reader of [7]."}


def test_search_returns_hybrid_hits_with_all_scores(built: Built) -> None:
    found = retriever(built).search(ctx(built), "compressing retrieved passages for readers",
                                    SearchFilters(as_of=AS_OF))
    assert found.hits and len(found.hits) <= PROFILES["fast"].return_top_k
    hit = found.hits[0]
    assert hit.channel == "hybrid" and hit.rrf_rank is not None
    assert hit.rerank_score is not None and hit.dense is not None
    assert all(h.chunk_id in found.chunks and h.paper_id in found.papers for h in found.hits)
    assert all(h.is_mock and h.run_id == ctx(built).run_id for h in found.hits)


def test_search_filters(built: Built) -> None:
    r = retriever(built)
    early = r.search(ctx(built), "retrieval readers", SearchFilters(as_of=date(2020, 12, 31)))
    assert early.hits and {h.paper_id for h in early.hits} == {W1}
    only_w4 = r.search(ctx(built), "retrieval readers",
                       SearchFilters(as_of=AS_OF, paper_ids=frozenset({W4})))
    assert {h.paper_id for h in only_w4.hits} == {W4}
    limitations = r.search(ctx(built), "retrieval readers",
                           SearchFilters(as_of=AS_OF, section_types=frozenset({"limitations"})))
    assert limitations.hits and all(
        limitations.chunks[h.chunk_id].section == "4 Limitations" for h in limitations.hits)
    published = r.search(ctx(built), "retrieval readers",
                         SearchFilters(as_of=AS_OF, publication_status=frozenset({"published"})))
    assert published.hits == []  # the only published paper with text was quarantined


def test_citing_respects_as_of_suspect_dates_and_context_order(built: Built) -> None:
    r = retriever(built)
    citers = r.citing(ctx(built), W1, AS_OF).citers
    assert [c.paper.title for c in citers] == ["Fixture citer with year only",
                                               "Fixture citer with contexts",
                                               "Fixture citer without contexts"]
    assert citers[0].date_source == "semantic_scholar.year"
    with_suspect = r.citing(ctx(built), W1, AS_OF, include_suspect=True).citers
    assert "Fixture citer dated before the cited paper" in {c.paper.title for c in with_suspect}
    assert r.citing(ctx(built), W1, date(2021, 3, 1)).citers[0].paper.title == \
        "Fixture citer with contexts"


def test_discover_assigns_roles_from_real_retrieval(built: Built) -> None:
    idea = IdeaProfile(idea_id="I-1", text="idea",
                       claims=[{"claim_id": "CL-1", "text": "compress retrieved passages"}],
                       domain_labels=[{"label": "nlp", "confidence": 1.0}],
                       run_id="R-01TESTSEARCH0000000000000",
                       created_at=datetime(2026, 11, 23, tzinfo=UTC),
                       producer="e1_idea@test", is_mock=True)
    corpus = discover(ctx(built), idea, retriever(built))
    roles = {(r.paper_id, r.role) for r in corpus.roles}
    assert {role for _, role in roles} == {"COMPETITOR", "GAP_SOURCE"}
    assert all(r.paper_id in corpus.papers for r in corpus.roles)
    assert corpus.created and all(rec.run_id == "R-01TESTSEARCH0000000000000"
                                  for rec in corpus.created)


def test_snapshot_membership_and_gold_force_inclusion(built: Built) -> None:
    with Session(built.engine) as session:
        forced = set(session.scalars(select(SnapshotPaperRow.paper_id).where(
            SnapshotPaperRow.snapshot_id == built.manifest["snapshot_id"],
            SnapshotPaperRow.forced.is_(True))))
        w2_links = session.scalar(select(PaperRecordRow.version_links).where(
            PaperRecordRow.paper_id == W2))
    # The gap row's source paper and the idea's anticipating paper; never the gold closing
    # paper W4 (Addendum 4 D1): it is in the snapshot only if discovery finds it.
    assert forced == {W1, W2_PREPRINT} and W4 not in forced
    assert w2_links == ["https://arxiv.org/abs/2103.00002"]


def test_eval_retrieval_ranks_the_closing_paper(built: Built) -> None:
    rows = load_gap_rows(built.request.gold_dir).valid  # type: ignore[arg-type]
    results = evaluate_rows(rows, snapshots={"nlp": built.manifest["snapshot_id"]},
                            retrievers={"nlp": retriever(built)}, engine=built.engine,
                            make_ctx=lambda as_of: ctx(built, as_of))
    (result,) = results
    assert result.status in {"ranked", "not_retrieved"}
    assert result.as_of == date(2021, 9, 20)
    n, recall = recall_summary(results)
    assert n == 1 and recall in {0.0, 1.0}


def test_the_build_resolves_available_dates_and_records_the_resolver(built: Built) -> None:
    """D2: a new snapshot records its date resolver and every member has a resolved date."""
    from engines.e2_corpus.date_store import load_available_dates
    from engines.e2_corpus.dates import RESOLVER_VERSION

    m = built.manifest
    assert m["date_resolver_version"] == RESOLVER_VERSION
    with Session(built.engine) as session:
        members = list(session.scalars(select(SnapshotPaperRow.paper_id).where(
            SnapshotPaperRow.snapshot_id == m["snapshot_id"])))
    dates = load_available_dates(built.engine, members)
    assert set(dates) == set(members)
    assert retriever(built).date_resolver_version == RESOLVER_VERSION


def test_without_a_key_semantic_scholar_is_used_from_the_cache_only(
        pg_url: str, tmp_path: Path) -> None:
    """D-132: a keyless build sends no Semantic Scholar request and says so in the manifest."""
    (tmp_path / "domains.yaml").write_text(
        "domains:\n  nlp:\n    label: test\n    queries:\n      - retrieval readers\n",
        encoding="utf-8")
    settings = Settings(_env_file=None, discovery_start_year=2020, relevance_min_score=-1.0,
                        snapshots_dir=tmp_path / "snapshots", pdfs_dir=tmp_path / "pdfs",
                        cache_dir=tmp_path / "cache", domains_file=tmp_path / "domains.yaml")
    api = FakeScholarlyApi(pdfs=pdfs())
    http = CachedHttp(tmp_path / "cache" / "http", client=api.client(), sleep=lambda s: None)
    engine = create_engine(pg_url)
    svc = BuildServices(settings=settings, profile=PROFILES["fast"], engine=engine,
                        openalex=OpenAlexClient(http), s2=SemanticScholarClient(http),
                        crossref=CrossrefClient(http), http=http,
                        embedder=MockEmbedder(dim=768), echo=lambda line: None, today=TODAY,
                        run_id="R-01TESTS2CACHEONLY000000000", is_mock=True)
    manifest = build_corpus(svc, BuildRequest("nlp", AS_OF, limit=3, with_citations=True))
    engine.dispose()
    assert api.hits("api.semanticscholar.org") == 0
    assert manifest["semantic_scholar_cache_only"] is True
    assert manifest["counts"]["discovered_openalex"] > 0
