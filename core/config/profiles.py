"""Depth profiles from docs/PLAN_ADDENDUM_1.md A3, stored as data."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from core.config.e5 import E5Thresholds
from core.config.e6 import E6Thresholds, E7Settings

ProfileName = Literal["fast", "full"]


class DepthProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: ProfileName
    discovery_candidates_per_domain: int
    include_gold_papers: bool
    passages_per_condition: int
    query_expansions_per_condition: int
    samples_per_judgment: int
    judgment_temperature: float
    majority_vote: bool
    disagreement_gives_undetermined: bool
    second_opinion: bool
    extraction_temperature: float
    extra_call_priority: tuple[str, ...]
    retrieval_candidates: int
    rerank_top_k: int
    return_top_k: int
    max_llm_calls: int
    e4_papers_per_role: int
    e4_chunks_per_paper: int
    e4_candidates_per_paper: int
    e5_max_gaps: int
    pool_size: int
    pool_citers_limit: int
    pool_search_limit: int
    pool_citer_search_limit: int
    e5: E5Thresholds = E5Thresholds()
    e6: E6Thresholds = E6Thresholds()
    e7: E7Settings = E7Settings()


_EXTRA_CALL_PRIORITY = (
    "second_opinion",
    "three_samples",
    "deeper_retrieval_and_query_expansion",
    "wider_e4_section_coverage",
)

PROFILES: dict[str, DepthProfile] = {
    "fast": DepthProfile(
        name="fast",
        discovery_candidates_per_domain=100,
        include_gold_papers=False,
        passages_per_condition=10,
        query_expansions_per_condition=0,
        samples_per_judgment=1,
        judgment_temperature=0.0,
        majority_vote=False,
        disagreement_gives_undetermined=False,
        second_opinion=False,
        extraction_temperature=0.0,
        extra_call_priority=_EXTRA_CALL_PRIORITY,
        retrieval_candidates=200,
        rerank_top_k=50,
        return_top_k=20,
        max_llm_calls=400,
        e4_papers_per_role=8,
        e4_chunks_per_paper=12,
        e4_candidates_per_paper=8,
        e5_max_gaps=8,
        pool_size=30,
        pool_citers_limit=200,
        pool_search_limit=25,
        pool_citer_search_limit=200,
        e5=E5Thresholds(),
    ),
    "full": DepthProfile(
        name="full",
        discovery_candidates_per_domain=200,
        include_gold_papers=True,
        passages_per_condition=30,
        query_expansions_per_condition=4,
        samples_per_judgment=3,
        judgment_temperature=0.5,
        majority_vote=True,
        disagreement_gives_undetermined=True,
        second_opinion=True,
        extraction_temperature=0.0,
        extra_call_priority=_EXTRA_CALL_PRIORITY,
        retrieval_candidates=300,
        rerank_top_k=100,
        return_top_k=30,
        max_llm_calls=1500,
        e4_papers_per_role=20,
        e4_chunks_per_paper=24,
        e4_candidates_per_paper=12,
        e5_max_gaps=30,
        pool_size=100,
        pool_citers_limit=1000,
        pool_search_limit=50,
        pool_citer_search_limit=200,
        e5=E5Thresholds(min_full_text_papers=30),
    ),
}
