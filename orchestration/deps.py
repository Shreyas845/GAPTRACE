"""Adapters and clients handed to the engines."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from adapters.embedder import Embedder
from adapters.mocks import MockEmbedder, MockNLI, MockReranker, MockScholarlySource
from adapters.nli import CrossEncoderNLI, NLIModel
from adapters.reranker import Reranker
from core.config import DepthProfile, Settings
from core.db import make_engine
from core.llm import LLMCache, LLMClient, MockLLM, QuotaScheduler, UsageLog
from core.provenance import utc_now
from engines.e1_idea import E1Output
from engines.e1_idea.mock import mock_e1_output
from engines.e2_corpus.mock_retriever import MockRetriever
from engines.e2_corpus.retrieval import Retriever, SnapshotRetriever
from engines.e4_evidence.mock import mock_closure_items, mock_competitor_items, mock_gap_items
from engines.e4_evidence.roles import ClosureItems, CompetitorItems, GapItems
from engines.e5_verify.conditions import ConditionDrafts, CriticNotes
from engines.e5_verify.conditions.mock import (
    mock_condition_drafts,
    mock_critic_notes,
    mock_second_opinion,
)
from engines.e5_verify.verify import SecondOpinion
from engines.e6_align import AnticipationAnswer, SecondOpinionAnswer
from engines.e6_align.mock import mock_anticipation, mock_second_opinion_e6
from engines.e7_feasibility import FeasibilityItems
from engines.e7_feasibility.measure import fixture_measurements, measure_hardware
from engines.e7_feasibility.mock import mock_feasibility

MOCK_RESPONDERS: dict[Any, Any] = {E1Output: mock_e1_output, GapItems: mock_gap_items,
                                   CompetitorItems: mock_competitor_items,
                                   ClosureItems: mock_closure_items,
                                   ConditionDrafts: mock_condition_drafts,
                                   CriticNotes: mock_critic_notes,
                                   SecondOpinion: mock_second_opinion,
                                   AnticipationAnswer: mock_anticipation,
                                   SecondOpinionAnswer: mock_second_opinion_e6,
                                   FeasibilityItems: mock_feasibility}


class PoolProvider(Protocol):
    """Gap closure pools for E5 in the workflow (Addendum 6 0.5; orchestration.verification
    .GraphPools). `assess` returns a PoolAssessment; failures raise PoolBuildFailed."""

    def assess(self, ctx: Any, gap: Any, source: Any, frozen: Any, llm: Any,
               nli: Any) -> Any: ...

    def pool_id(self, ctx: Any, gap: Any, source: Any, frozen: Any) -> str: ...

    def papers(self, paper_ids: Any) -> dict[str, Any]:
        """Stored PaperRecords of pool papers (for titles in the report)."""
        ...


@dataclass
class EngineDeps:
    llm: LLMClient
    usage: UsageLog
    nli: NLIModel
    embedder: Embedder
    reranker: Reranker
    retriever: Retriever
    profile: DepthProfile
    is_mock: bool
    clock: Callable[[], datetime] = utc_now
    pools: PoolProvider | None = None
    measure: Callable[[], dict[str, dict[str, Any]]] = fixture_measurements
    evaluation_basis: dict[str, Any] | None = None
    # Set by the runner: idea mode (typed idea on a real snapshot) turns the idea-mode guards
    # on; domain_banner is the one domain line printed above the report (routing.banner).
    scope_guards: bool = False
    report_label: str = ""
    idea_mode: bool = False
    domain_banner: str = ""


def _mock_llm(settings: Settings, usage: UsageLog) -> LLMClient:
    return LLMClient([], cache=LLMCache(settings.cache_dir), scheduler=QuotaScheduler(),
                     usage=usage, mock=MockLLM(MOCK_RESPONDERS))


def build_mock_deps(settings: Settings, profile: DepthProfile, corpus_dir: Path) -> EngineDeps:
    usage = UsageLog()
    embedder, reranker = MockEmbedder(dim=settings.embedding_dim), MockReranker()
    retriever = MockRetriever(MockScholarlySource(corpus_dir), embedder, reranker)
    return EngineDeps(llm=_mock_llm(settings, usage), usage=usage, nli=MockNLI(),
                      embedder=embedder, reranker=reranker, retriever=retriever,
                      profile=profile, is_mock=True)


def build_snapshot_deps(settings: Settings, profile: DepthProfile, snapshot_id: str, *,
                        real_llm: bool = False, max_calls: int | None = None,
                        pools: bool = False,
                        echo: Callable[[str], None] | None = None,
                        offline: bool = False) -> EngineDeps:
    """Real retrieval over a stored snapshot. With `real_llm`, the LLM roles call the
    providers in .env (budget: `max_calls`, default the profile's max_llm_calls) and the run
    is not a mock run. With `pools`, E5 verifies each gap on its cached closure pool (built
    on first use, like verify-gap) instead of this run's snapshot hits (Addendum 6 0.5)."""
    from orchestration.services import (
        make_build_services,
        make_embedder,
        make_llm,
        make_reranker,
    )
    from orchestration.verification import GraphPools

    embedder, reranker = make_embedder(settings), make_reranker(settings)
    retriever = SnapshotRetriever(make_engine(settings.database_url), snapshot_id, embedder,
                                  reranker, query_instruction=settings.embedder_query_instruction,
                                  targeted_min_score=settings.targeted_min_rerank_score)
    if real_llm:
        llm = make_llm(settings, max_calls=max_calls or profile.max_llm_calls, command="run",
                       offline=offline)
        usage = llm.usage
    else:
        usage = UsageLog()
        llm = _mock_llm(settings, usage)
    provider = None
    if pools:
        svc = make_build_services(settings, profile, run_id="pending", echo=echo or _quiet,
                                  engine=retriever.engine, embedder=embedder)
        provider = GraphPools(svc, reranker, settings.embedder_query_instruction,
                              offline=offline)
    return EngineDeps(llm=llm, usage=usage, nli=CrossEncoderNLI(settings.nli_model),
                      embedder=embedder, reranker=reranker, retriever=retriever,
                      profile=profile, is_mock=not real_llm, pools=provider,
                      measure=measure_hardware if real_llm else fixture_measurements)


def _quiet(message: str) -> None:
    return None
