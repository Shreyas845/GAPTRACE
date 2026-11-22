"""Adapters and clients handed to the engines. Phase 1 builds mocks only."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from adapters.embedder import Embedder
from adapters.mocks import MockEmbedder, MockNLI, MockReranker, MockScholarlySource
from adapters.nli import NLIModel
from adapters.reranker import Reranker
from core.config import DepthProfile, Settings
from core.llm import LLMCache, LLMClient, MockLLM, QuotaScheduler, UsageLog
from core.provenance import utc_now
from engines.e1_idea import IdeaDraft
from engines.e1_idea.mock import mock_idea_draft


@dataclass
class EngineDeps:
    llm: LLMClient
    usage: UsageLog
    nli: NLIModel
    embedder: Embedder
    reranker: Reranker
    scholarly: MockScholarlySource
    profile: DepthProfile
    is_mock: bool
    clock: Callable[[], datetime] = utc_now


def build_mock_deps(settings: Settings, profile: DepthProfile, corpus_dir: Path) -> EngineDeps:
    usage = UsageLog()
    llm = LLMClient([], cache=LLMCache(settings.cache_dir),
                    scheduler=QuotaScheduler(), usage=usage,
                    mock=MockLLM({IdeaDraft: mock_idea_draft}))
    return EngineDeps(llm=llm, usage=usage, nli=MockNLI(),
                      embedder=MockEmbedder(dim=settings.embedding_dim),
                      reranker=MockReranker(), scholarly=MockScholarlySource(corpus_dir),
                      profile=profile, is_mock=True)
