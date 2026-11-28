"""Phase 4A C3: offline end to end (fake APIs, generated PDFs, mock LLM and models).

A dev row's gap is formed from its quote, its conditions are frozen by the mock LLM and
stored, and only then is its closure pool built from the window. The gold trap makes any
read of a gold answer field outside eval code fail. Eval code then finds the closing paper.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from sqlalchemy import Engine, create_engine, select
from sqlalchemy.orm import Session

from adapters.http_client import CachedHttp
from adapters.mocks import MockEmbedder, MockReranker
from adapters.scholarly.arxiv import ArxivClient
from adapters.scholarly.crossref import CrossrefClient
from adapters.scholarly.openalex import OpenAlexClient
from adapters.scholarly.semantic_scholar import SemanticScholarClient
from contracts.ids import paper_id
from core.config import PROFILES, Settings
from core.db.models import ChunkRow, DocumentRow, GapPoolPaperRow
from core.llm import LLMCache, LLMClient, MockLLM, QuotaScheduler
from engines.common import ConditionsNotFrozen, EngineContext
from engines.e2_corpus.build import BuildRequest, BuildServices, build_corpus
from engines.e2_corpus.paper_text import DbPaperText
from engines.e2_corpus.pool import PoolRequest, build_gap_pool, pool_papers_as_of
from eval.gold_loaders import GAP_COLUMNS, IDEA_COLUMNS, gap_row_input
from eval.pool_eval import pool_targets, score_pools
from orchestration.deps import MOCK_RESPONDERS
from orchestration.gap_rows import (
    find_source,
    freeze_conditions,
    prepare_gap,
    review_markdown,
    stored_frozen_conditions,
)
from tests.fakes.pdfs import make_paper_pdf
from tests.fakes.scholarly_api import FakeScholarlyApi
from tests.unit.test_gold_leakage import gold_trap  # noqa: F401 (fixture)

pytestmark = pytest.mark.db

TODAY = date(2026, 11, 23)
SNAPSHOT_AS_OF = date(2021, 12, 31)
POOL_AS_OF = date(2024, 12, 31)
W1 = paper_id(doi="10.48550/arxiv.2005.00001")
W3 = paper_id(doi="10.0000/fixture.journal.003")
W4 = paper_id(doi="10.48550/arxiv.2109.00004")
QUOTE = ("Our reader processes all retrieved passages at full length, so inference cost grows "
         "with the number of passages.")
GOLD_ROW = (f'TG1,Tester,nlp,arXiv:2005.00001,2020,"{QUOTE}",4 Limitations,EXPLICIT,'
            'arXiv:2109.00004,20-09-2021,Shows it.,PARTIALLY_ADDRESSED,2,synthetic test row')
IDEA_ROW = ('TI1,Tester,nlp,"Compress passages before reading. Keep accuracy close. Test it on '
            'question answering.",ANTICIPATED,arXiv:2103.00002,,synthetic test idea')
FEED = (Path(__file__).resolve().parents[1] / "fixtures" / "api" / "arxiv_feed.xml").read_text(
    encoding="utf-8")


@dataclass
class World:
    svc: BuildServices
    api: FakeScholarlyApi
    engine: Engine
    gold: Path
    snapshot_id: str


@pytest.fixture(scope="module")
def world(pg_url: str, tmp_path_factory: pytest.TempPathFactory) -> Iterator[World]:
    root = tmp_path_factory.mktemp("pool")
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
    pdfs = {"https://arxiv.org/pdf/2005.00001": make_paper_pdf(
                title="Fixture Study of Retrieval Augmented Readers"),
            "https://arxiv.org/pdf/2109.00004": make_paper_pdf(
                title="Fixture Retrieval Augmented Generation With Long Contexts"),
            "https://arxiv.org/pdf/2103.00002": make_paper_pdf(
                title="Fixture Compression of Retrieved Passages")}
    api = FakeScholarlyApi(pdfs=pdfs, arxiv_feed=FEED)
    http = CachedHttp(root / "cache" / "http", client=api.client(), sleep=lambda s: None)
    engine = create_engine(pg_url)
    svc = BuildServices(settings=settings, profile=PROFILES["fast"], engine=engine,
                        openalex=OpenAlexClient(http), s2=SemanticScholarClient(http),
                        crossref=CrossrefClient(http), http=http,
                        embedder=MockEmbedder(dim=768), echo=lambda line: None, today=TODAY,
                        run_id="R-01TESTGAPPOOL0000000000000", is_mock=True,
                        arxiv=ArxivClient(http))
    manifest = build_corpus(svc, BuildRequest("nlp", SNAPSHOT_AS_OF, limit=10,
                                              with_citations=False, gold_dir=gold))
    yield World(svc, api, engine, gold, manifest["snapshot_id"])
    engine.dispose()


def mock_llm() -> LLMClient:
    return LLMClient([], cache=LLMCache(Path("unused")), scheduler=QuotaScheduler(),
                     mock=MockLLM(MOCK_RESPONDERS))


def ctx(w: World) -> EngineContext:
    return EngineContext(run_id="R-01TESTGAPPOOL0000000000000", as_of=TODAY, is_mock=True,
                         profile=PROFILES["fast"], corpus_snapshot_id=w.snapshot_id,
                         clock=lambda: datetime(2026, 11, 26, 12, tzinfo=UTC))


def test_gap_row_to_frozen_conditions_to_pool_without_reading_gold(
        world: World, gold_trap: None) -> None:  # noqa: F811
    row = gap_row_input(world.gold, "TG1")
    assert row is not None
    found = find_source(world.engine, row.source_paper)
    assert found is not None and found[1].paper_id == W1
    prepared = prepare_gap(ctx(world), world.engine, DbPaperText(world.engine), row, found[1],
                           arxiv=world.svc.arxiv, today=TODAY, label=found[0])
    assert "full length" in prepared.source_text
    assert prepared.quote_gap.evidence is not None  # the quote is in the canonical text
    assert prepared.gap.eligible and prepared.t0 == date(2020, 5, 4)

    # D4: no closure retrieval before the conditions are frozen
    before = len(world.api.requests)
    with pytest.raises(ConditionsNotFrozen):
        build_gap_pool(world.svc, MockReranker(), PoolRequest(
            prepared.gap, [], found[1], prepared.t0, POOL_AS_OF))
    assert len(world.api.requests) == before

    freeze_conditions(ctx(world), world.engine, prepared, mock_llm())
    frozen = stored_frozen_conditions(world.engine, prepared.gap.gap_id)
    assert frozen and all(c.review_state == "FROZEN" and c.frozen_at for c in frozen)
    assert "## TG1: gap" in review_markdown([prepared])

    result = build_gap_pool(world.svc, MockReranker(), PoolRequest(
        prepared.gap, frozen, found[1], prepared.t0, POOL_AS_OF))
    cov = result.coverage
    assert cov["window"] == {"start_exclusive": "2020-05-04", "end_inclusive": "2024-12-31"}
    assert set(cov["candidates_per_source"]) >= {"openalex_citers", "openalex_citer_search",
                                                 "openalex_search", "arxiv_search"}
    assert "W9000000001" in cov["source_work_ids"]  # every OpenAlex record of the source
    arxiv_queries = [q["query"] for q in cov["queries"] if q["source"].startswith("arxiv")]
    assert arxiv_queries and all(q.count(" AND ") <= 2 for q in arxiv_queries)
    searched_citers = [r for r in world.api.requests
                       if "cites:" in r.url.params.get("filter", "")
                       and r.url.params.get("search")]
    assert searched_citers  # relevance-ranked citers, in addition to date-ascending ones
    assert any("semantic_scholar" in s for s in cov["source_skips"])  # no key: skipped
    citer_calls = [r for r in world.api.requests if "cites:" in r.url.params.get("filter", "")]
    ascending = [r for r in citer_calls if not r.url.params.get("search")]
    assert ascending and all(r.url.params["sort"] == "publication_date:asc"
                             for r in ascending)
    ids = {p["paper_id"] for p in result.papers}
    assert W1 not in ids  # the source paper is never its own closure candidate
    by_id = {p["paper_id"]: p for p in result.papers}
    assert W4 in by_id and by_id[W4]["selected"]  # found by the window search, not by gold
    assert all(p["available_date"] is None or p["available_date"] > date(2020, 5, 4)
               for p in result.papers if p["rank"] is not None)
    with Session(world.engine) as session:
        w3_doc = by_id.get(W3, {}).get("document_id")
        assert by_id[W3]["abstract_only"] is None or w3_doc is None  # closed, no abstract
        abstract_docs = session.scalars(select(DocumentRow.document_id).where(
            DocumentRow.parser == "abstract-only")).all()
        selected_docs = [p["document_id"] for p in result.papers if p["abstract_only"]]
        assert set(selected_docs) <= set(abstract_docs)
        assert session.scalar(select(ChunkRow.chunk_id).where(
            ChunkRow.document_id.in_(selected_docs or ["none"]))) is not None or \
            not selected_docs

    # an earlier as_of filters the same pool by available_date
    early = pool_papers_as_of(world.engine, result.pool_id, date(2021, 12, 31))
    assert {p["paper_id"] for p in early} < {p["paper_id"] for p in result.papers
                                              if p["selected"]}
    assert all(p["available_date"] <= date(2021, 12, 31) for p in early)

    # building again reuses the stored pool without any request
    before = len(world.api.requests)
    again = build_gap_pool(world.svc, MockReranker(), PoolRequest(
        prepared.gap, frozen, found[1], prepared.t0, POOL_AS_OF))
    assert again.reused and again.pool_id == result.pool_id
    assert len(world.api.requests) == before


def test_eval_code_finds_the_closing_paper_in_the_pool(world: World) -> None:
    targets = pool_targets(world.gold)
    assert [(t.row_id, t.as_of) for t in targets.targets] == [("TG1", date(2021, 10, 20))]
    with Session(world.engine) as session:
        pool_id = session.scalar(select(GapPoolPaperRow.pool_id).where(
            GapPoolPaperRow.paper_id == W4).limit(1))
    assert pool_id is not None
    (scored,) = score_pools(world.engine, world.gold, {"TG1": pool_id})
    assert scored["in_candidates"] and scored["selected"] and scored["rank"] >= 1


def test_verify_gap_stores_append_only_verdicts_with_details(world: World) -> None:
    """A2/V7 offline: E5 on the pool, a verdict per as_of, details with quotes and offsets."""
    from adapters.mocks import MockNLI
    from core.db.models import VerdictDetailRow
    from orchestration.verification import format_verdict, load_details, verify_prepared

    row = gap_row_input(world.gold, "TG1")
    assert row is not None
    found = find_source(world.engine, row.source_paper)
    assert found is not None
    prepared = prepare_gap(ctx(world), world.engine, DbPaperText(world.engine), row, found[1],
                           arxiv=world.svc.arxiv, today=TODAY, label=found[0])
    if not stored_frozen_conditions(world.engine, prepared.gap.gap_id):
        freeze_conditions(ctx(world), world.engine, prepared, mock_llm())
    after = verify_prepared(world.svc, MockReranker(), MockNLI(), mock_llm(), prepared,
                            POOL_AS_OF, run_id="R-01TESTVERIFY00000000000000", is_mock=True)
    before = verify_prepared(world.svc, MockReranker(), MockNLI(), mock_llm(), prepared,
                             date(2021, 6, 30), run_id="R-01TESTVERIFY00000000000001",
                             is_mock=True)
    for outcome in (after, before):
        assert outcome.incomplete is None and outcome.status in {
            "OPEN", "PARTIALLY_ADDRESSED", "CLOSED", "UNDETERMINED"}
        assert outcome.details["rules_version"] == "e5-rules-2"
        assert outcome.details["thresholds_hash"] and outcome.details["pool_id"]
    # one pool per gap at the latest as_of (D6); a coverage-blocked run widens it (V8)
    if before.details["search_rounds"] == 0:
        assert after.pool_id == before.pool_id
    else:
        assert before.details["pool_coverage"]["cap"] > 30
        assert before.details["search_rounds"] <= 2
    stored = load_details(world.engine, prepared.gap.gap_id)
    assert {d["as_of"] for d in stored} >= {"2024-12-31", "2021-06-30"}
    text = format_verdict(after.details)
    assert "Verdict for TG1" in text and "pool GP-" in text
    with Session(world.engine) as session:
        assert session.scalar(select(VerdictDetailRow.detail_id).where(
            VerdictDetailRow.detail_id == after.detail_id)) is not None
