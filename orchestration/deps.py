"""Adapters and clients handed to the engines."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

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

MOCK_RESPONDERS: dict[Any, Any] = {E1Output: mock_e1_output, GapItems: mock_gap_items,
                                   CompetitorItems: mock_competitor_items,
                                   ClosureItems: mock_closure_items,
                                   ConditionDrafts: mock_condition_drafts,
                                   CriticNotes: mock_critic_notes,
                                   SecondOpinion: mock_second_opinion}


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
                        real_llm: bool = False, max_calls: int | None = None) -> EngineDeps:
    """Real retrieval over a stored snapshot. With `real_llm`, E1 and E4 call the providers in
    .env (budget: `max_calls`, default the profile's max_llm_calls) and the run is not a mock
    run; E5-E8 are still stubs and flag their own records is_mock (D-105)."""
    from orchestration.services import make_embedder, make_llm, make_reranker

    embedder, reranker = make_embedder(settings), make_reranker(settings)
    retriever = SnapshotRetriever(make_engine(settings.database_url), snapshot_id, embedder,
                                  reranker, query_instruction=settings.embedder_query_instruction,
                                  targeted_min_score=settings.targeted_min_rerank_score)
    if real_llm:
        llm = make_llm(settings, max_calls=max_calls or profile.max_llm_calls, command="run")
        usage = llm.usage
    else:
        usage = UsageLog()
        llm = _mock_llm(settings, usage)
    return EngineDeps(llm=llm, usage=usage, nli=CrossEncoderNLI(settings.nli_model),
                      embedder=embedder, reranker=reranker, retriever=retriever,
                      profile=profile, is_mock=not real_llm)
