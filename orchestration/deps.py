"""Adapters and clients handed to the engines."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from adapters.embedder import Embedder
from adapters.mocks import MockEmbedder, MockNLI, MockReranker, MockScholarlySource
from adapters.nli import CrossEncoderNLI, NLIModel
from adapters.reranker import Reranker
from core.config import DepthProfile, Settings
from core.db import make_engine
from core.llm import LLMCache, LLMClient, MockLLM, QuotaScheduler, UsageLog
from core.provenance import utc_now
from engines.e1_idea import IdeaDraft
from engines.e1_idea.mock import mock_idea_draft
from engines.e2_corpus.mock_retriever import MockRetriever
from engines.e2_corpus.retrieval import Retriever, SnapshotRetriever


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
                     usage=usage, mock=MockLLM({IdeaDraft: mock_idea_draft}))


def build_mock_deps(settings: Settings, profile: DepthProfile, corpus_dir: Path) -> EngineDeps:
    usage = UsageLog()
    embedder, reranker = MockEmbedder(dim=settings.embedding_dim), MockReranker()
    retriever = MockRetriever(MockScholarlySource(corpus_dir), embedder, reranker)
    return EngineDeps(llm=_mock_llm(settings, usage), usage=usage, nli=MockNLI(),
                      embedder=embedder, reranker=reranker, retriever=retriever,
                      profile=profile, is_mock=True)


def build_snapshot_deps(settings: Settings, profile: DepthProfile, snapshot_id: str) -> EngineDeps:
    """Real retrieval over a stored snapshot. E1 and the E4-E8 stubs are still Phase 1 mocks,
    so everything this run produces stays flagged is_mock."""
    from orchestration.services import make_embedder, make_reranker

    usage = UsageLog()
    embedder, reranker = make_embedder(settings), make_reranker(settings)
    retriever = SnapshotRetriever(make_engine(settings.database_url), snapshot_id, embedder,
                                  reranker, query_instruction=settings.embedder_query_instruction,
                                  targeted_min_score=settings.targeted_min_rerank_score)
    return EngineDeps(llm=_mock_llm(settings, usage), usage=usage,
                      nli=CrossEncoderNLI(settings.nli_model), embedder=embedder,
                      reranker=reranker, retriever=retriever, profile=profile, is_mock=True)
