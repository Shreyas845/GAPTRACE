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
from typing import Any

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
        assert outcome.details["rules_version"] == "e5-rules-3"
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


def test_a_pool_document_chunked_under_another_record_of_the_paper_is_not_a_keyerror(
        world: World) -> None:
    """TH-I01 (G-1a5c9b6430a19300): two records of one paper share one PDF document, and its
    chunks carry the other record's ID, which is not a pool paper. The passage belongs to the
    pool paper that owns the document; before the fix this raised KeyError."""
    from sqlalchemy import update

    from contracts.models import ClosureCondition, PaperRecord
    from core.db import repository
    from engines.e2_corpus.pool import pool_passages

    with Session(world.engine) as session:
        pool_id = session.scalar(select(GapPoolPaperRow.pool_id).where(
            GapPoolPaperRow.paper_id == W4, GapPoolPaperRow.selected.is_(True)).limit(1))
        doc = session.scalar(select(GapPoolPaperRow.document_id).where(
            GapPoolPaperRow.pool_id == pool_id, GapPoolPaperRow.paper_id == W4))
        source = repository.load_in(session, PaperRecord, "paper_id", [W1])[0]
    assert pool_id and doc
    probe = ClosureCondition(
        condition_id="K-dupdoc", gap_id="G-dupdoc", text="long contexts retrieval generation",
        required=True, review_state="FROZEN", frozen_at=datetime(2026, 11, 26, tzinfo=UTC),
        version=1, run_id="R-01TESTGAPPOOL0000000000000",
        created_at=datetime(2026, 11, 26, tzinfo=UTC), producer="test", is_mock=True)
    with Session(world.engine) as session, session.begin():
        session.execute(update(ChunkRow).where(ChunkRow.document_id == doc)
                        .values(paper_id="P-otherrecordofw4"))
    try:
        found = pool_passages(world.engine, world.svc.embedder, MockReranker(), pool_id,
                              POOL_AS_OF, [probe], source, 50, search="exact")
    finally:
        with Session(world.engine) as session, session.begin():
            session.execute(update(ChunkRow).where(ChunkRow.document_id == doc)
                            .values(paper_id=W4))
    mine = [p for p in found.by_condition["K-dupdoc"] if p.chunk.document_id == doc]
    assert mine and all(p.paper.paper_id == W4 for p in mine)


class _Refuses:
    """An embedder or reranker that fails if called: a stored ranking must not need one."""

    model_id = "test-model"

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("embedder called although a ranking is stored")

    def score(self, query: str, texts: list[str]) -> list[float]:
        raise AssertionError("reranker called although a ranking is stored")


class _NamedReranker(MockReranker):
    model_id = "test-model"


class _NamedEmbedder:
    model_id = "test-model"

    def __init__(self, inner: object) -> None:
        self.inner = inner

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed(texts)  # type: ignore[attr-defined]


class _Captured(Exception):
    pass


class _CaptureLLM:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def structured(self, messages: list[dict[str, str]], schema: object,
                   **_: object) -> object:
        import json
        self.messages.append(json.dumps(messages, ensure_ascii=False, sort_keys=True))
        raise _Captured


def _closure_prompt(found: object, condition: object, source_title: str) -> str:
    from engines.e4_evidence.roles import ClosurePassage, extract_closure_batch

    llm = _CaptureLLM()
    passages = [ClosurePassage(p.chunk, p.paper, p.abstract_only)
                for p in found.by_condition[condition.condition_id]]  # type: ignore[attr-defined]
    with pytest.raises(_Captured):
        extract_closure_batch(EngineContext(run_id="R-01TESTRANK0000000000000000",
                                            as_of=POOL_AS_OF, is_mock=True,
                                            profile=PROFILES["fast"], corpus_snapshot_id="S-test"),
                              passages, condition.condition_id,  # type: ignore[attr-defined]
                              condition.text, source_title,  # type: ignore[attr-defined]
                              lambda _d: None, llm)  # type: ignore[arg-type]
    return llm.messages[0]


@pytest.mark.parametrize("search", ["exact", "ann"])
def test_a_stored_ranking_is_read_back_and_gives_byte_identical_prompts(
        world: World, search: str) -> None:
    """D-186: the first E5 use of a pool stores each condition's ranking; a later run of the
    same pool, condition and date reads it (no embedder or reranker call), so the closure
    prompt is byte-identical whatever else the corpus gained. Holds in both search modes
    (D-188), each under its own ranking version."""
    from contracts.models import ClosureCondition, PaperRecord
    from core.db import repository
    from core.db.models import PoolRankingRow
    from engines.e2_corpus.pool import RANKING_VERSIONS, pool_passages

    with Session(world.engine) as session:
        pool_id = session.scalar(select(GapPoolPaperRow.pool_id).where(
            GapPoolPaperRow.paper_id == W4, GapPoolPaperRow.selected.is_(True)).limit(1))
        source = repository.load_in(session, PaperRecord, "paper_id", [W1])[0]
    assert pool_id
    cond = ClosureCondition(
        condition_id=f"K-stored-rank-{search}", gap_id="G-stored-rank",
        text="retrieval augmented generation with long contexts", required=True,
        review_state="FROZEN", frozen_at=datetime(2026, 11, 26, tzinfo=UTC), version=1,
        run_id="R-01TESTGAPPOOL0000000000000", created_at=datetime(2026, 11, 26, tzinfo=UTC),
        producer="test", is_mock=True)
    embedder, reranker = _NamedEmbedder(world.svc.embedder), _NamedReranker()
    first = pool_passages(world.engine, embedder, reranker, pool_id, POOL_AS_OF, [cond],
                          source, 5, search=search,  # type: ignore[arg-type]
                          run_id="R-01TESTRANK0000000000000001", is_mock=True)
    again = pool_passages(world.engine, _Refuses(), _Refuses(), pool_id,  # type: ignore[arg-type]
                          POOL_AS_OF, [cond], source, 5, search=search,  # type: ignore[arg-type]
                          run_id="R-01TESTRANK0000000000000002", is_mock=True)
    ranked = [(p.chunk.chunk_id, p.rerank) for p in first.by_condition[cond.condition_id]]
    assert ranked and ranked == [(p.chunk.chunk_id, p.rerank)
                                 for p in again.by_condition[cond.condition_id]]
    assert _closure_prompt(first, cond, source.title).encode() == \
        _closure_prompt(again, cond, source.title).encode()
    with Session(world.engine) as session:
        rows = session.scalars(select(PoolRankingRow).where(
            PoolRankingRow.pool_id == pool_id,
            PoolRankingRow.condition_id == cond.condition_id)).all()
    assert len(rows) == 1  # stored once, by the first run, then only read
    row = rows[0]
    assert row.run_id == "R-01TESTRANK0000000000000001" and row.is_mock
    assert row.ranking_version == RANKING_VERSIONS[search] and row.k == 5
    assert [r[0] for r in row.ranked] == [c for c, _ in ranked]
    assert [r[1] for r in row.ranked] == list(range(1, len(ranked) + 1))
    assert set(row.ranked[i][0] for i in range(len(ranked))) <= set(row.dense_ids)


def test_without_a_run_id_nothing_is_stored_or_read(world: World) -> None:
    """Baselines B1/B2 rank on every call, as before D-186."""
    from contracts.models import ClosureCondition, PaperRecord
    from core.db import repository
    from core.db.models import PoolRankingRow
    from engines.e2_corpus.pool import pool_passages

    with Session(world.engine) as session:
        pool_id = session.scalar(select(GapPoolPaperRow.pool_id).where(
            GapPoolPaperRow.paper_id == W4, GapPoolPaperRow.selected.is_(True)).limit(1))
        source = repository.load_in(session, PaperRecord, "paper_id", [W1])[0]
        before = len(session.scalars(select(PoolRankingRow.ranking_id)).all())
    assert pool_id
    cond = ClosureCondition(
        condition_id="K-no-store", gap_id="G-no-store", text="passage compression readers",
        required=True, review_state="FROZEN", frozen_at=datetime(2026, 11, 26, tzinfo=UTC),
        version=1, run_id="R-01TESTGAPPOOL0000000000000",
        created_at=datetime(2026, 11, 26, tzinfo=UTC), producer="test", is_mock=True)
    found = pool_passages(world.engine, world.svc.embedder, MockReranker(), pool_id,
                          POOL_AS_OF, [cond], source, 5, search="exact")
    assert found.by_condition[cond.condition_id]
    with Session(world.engine) as session:
        assert len(session.scalars(select(PoolRankingRow.ranking_id)).all()) == before


def _pool_and_source(world: World) -> tuple[str, Any]:
    from contracts.models import PaperRecord
    from core.db import repository

    with Session(world.engine) as session:
        pool_id = session.scalar(select(GapPoolPaperRow.pool_id).where(
            GapPoolPaperRow.paper_id == W4, GapPoolPaperRow.selected.is_(True)).limit(1))
        source = repository.load_in(session, PaperRecord, "paper_id", [W1])[0]
    assert pool_id
    return pool_id, source


def test_exact_pool_search_returns_every_candidate_asked_for(world: World) -> None:
    """D-188: in exact mode a condition gets DENSE_CANDIDATES dense candidates whenever the
    pool has that many eligible chunks, and otherwise every eligible chunk."""
    from contracts.models import ClosureCondition
    from core.db.models import PoolRankingRow
    from engines.e2_corpus.pool import DENSE_CANDIDATES, pool_passages

    pool_id, source = _pool_and_source(world)
    cond = ClosureCondition(
        condition_id="K-exact-count", gap_id="G-exact-count",
        text="retrieval augmented generation with long contexts", required=True,
        review_state="FROZEN", frozen_at=datetime(2026, 11, 26, tzinfo=UTC), version=1,
        run_id="R-01TESTGAPPOOL0000000000000", created_at=datetime(2026, 11, 26, tzinfo=UTC),
        producer="test", is_mock=True)
    found = pool_passages(world.engine, world.svc.embedder, MockReranker(), pool_id,
                          POOL_AS_OF, [cond], source, 5, search="exact",
                          run_id="R-01TESTRANK0000000000000003", is_mock=True)
    eligible = _eligible_chunks(world, pool_id, source)
    with Session(world.engine) as session:
        row = session.scalars(select(PoolRankingRow).where(
            PoolRankingRow.condition_id == cond.condition_id)).one()
    assert len(row.dense_ids) == min(DENSE_CANDIDATES, len(eligible))
    assert set(row.dense_ids) <= eligible
    assert len(found.by_condition[cond.condition_id]) == min(5, len(eligible))


def _eligible_chunks(world: World, pool_id: str, source: object) -> set[str]:
    """The chunks pool_passages ranks: embedded chunks of the pool's usable documents."""
    from engines.e2_corpus.chunking import CHUNKER_VERSION
    from engines.e2_corpus.pool import pool_papers_as_of

    papers = pool_papers_as_of(world.engine, pool_id, POOL_AS_OF)
    docs = [p["document_id"] for p in papers
            if p["paper_id"] != source.paper_id and p["document_id"]]  # type: ignore[attr-defined]
    with Session(world.engine) as session:
        return set(session.scalars(select(ChunkRow.chunk_id).where(
            ChunkRow.document_id.in_(docs), ChunkRow.chunker_version == CHUNKER_VERSION,
            ChunkRow.embedding.is_not(None))))


def test_the_switch_restores_the_ann_query_and_exact_is_filter_first(world: World) -> None:
    """D-188: with the planner pushed onto the HNSW index and ef_search = 1, the "ann" query
    (the pre-D-188 SQL) is truncated after the index scan, as in docs/INDEX_FINDING.md; the
    "exact" query filters first and returns every candidate asked for, in exact distance
    order (ties by chunk ID)."""
    import math

    from sqlalchemy import text

    from engines.e2_corpus.pool import _DENSE_SQL, dense_candidates

    with Session(world.engine) as session:
        rows = session.execute(select(ChunkRow.chunk_id, ChunkRow.embedding).where(
            ChunkRow.embedding.is_not(None)).order_by(ChunkRow.chunk_id)).all()
    assert len(rows) >= 6
    ids = [r[0] for r in rows[::2]]  # a pool of every other chunk
    vecs = {r[0]: [float(x) for x in r[1]] for r in rows}
    query = world.svc.embedder.embed(["retrieval augmented generation"])[0]

    def dist(cid: str) -> float:
        v = vecs[cid]
        dot = sum(a * b for a, b in zip(v, query, strict=True))
        return 1 - dot / (math.sqrt(sum(a * a for a in v)) * math.sqrt(sum(b * b for b in query)))

    n = len(ids)
    with world.engine.connect() as conn:
        conn.execute(text("SET enable_seqscan = off"))
        conn.execute(text("SET enable_bitmapscan = off"))
        conn.execute(text("SET enable_sort = off"))  # only the index can order the "ann" query
        conn.execute(text("SET hnsw.ef_search = 1"))
        ann = dense_candidates(conn, query, ids, n, "ann")
        exact = dense_candidates(conn, query, ids, n, "exact")
        plans = {}
        for mode in ("ann", "exact"):
            sql = _DENSE_SQL[mode].replace(":ids", "(" + ",".join(f"'{i}'" for i in ids) + ")")
            plans[mode] = "\n".join(r[0] for r in conn.execute(
                text("EXPLAIN " + sql.replace(":n", str(n))),
                {"q": "[" + ",".join(f"{x:.7f}" for x in query) + "]"}).all())
        conn.rollback()
    assert "ix_chunks_embedding_hnsw" in plans["ann"]
    assert "ix_chunks_embedding_hnsw" not in plans["exact"]
    assert len(ann) < n  # truncated by the post-filter
    assert len(exact) == n
    assert set(exact) == set(ids)
    d = [dist(c) for c in exact]
    assert all(a <= b + 1e-6 for a, b in zip(d, d[1:], strict=False))  # exact distance order


def test_an_unknown_pool_search_mode_is_refused(world: World) -> None:
    from engines.e2_corpus.pool import dense_candidates

    with world.engine.connect() as conn, pytest.raises(ValueError, match="pool search"):
        dense_candidates(conn, [0.0], ["C-x"], 1, "fast")  # type: ignore[arg-type]
