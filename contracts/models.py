"""Pydantic v2 contract models. See docs/PLAN.md section 4.1.

Every module talks only through these models, schema_version "1.0", frozen at
the end of Phase 0. A field change here requires a docs/DECISIONS.md entry and
a schema_version bump (docs/PLAN.md section 5.2, rule 4).
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from contracts.base import BaseContract
from contracts.enums import (
    Anticipation,
    ConditionReview,
    ConditionState,
    EvidenceAdequacy,
    EvidenceStrength,
    EvidenceType,
    GapAlignment,
    GapOutcome,
    GapStatus,
    PaperRole as PaperRoleValue,
    RetrievalChannel,
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Claim(StrictModel):
    claim_id: str
    text: str
    facets: list[str] = Field(default_factory=list)


class DomainLabel(StrictModel):
    label: str
    confidence: float


class FeasibilityDimensionRating(StrictModel):
    rating: str
    rationale: str


class RunContext(BaseContract):
    """Orchestrator -> all."""

    run_id: str  # overrides BaseContract: always present, this record's own identity
    as_of_date: date
    corpus_snapshot_id: str
    config_hash: str


class IdeaProfile(BaseContract):
    """E1 -> E2, E6, E7."""

    idea_id: str
    text: str
    constraints: dict[str, Any] | None = None
    claims: list[Claim] = Field(default_factory=list)
    target_problems: list[str] = Field(default_factory=list)
    domain_labels: list[DomainLabel] = Field(default_factory=list)
    ambiguity_flags: list[str] = Field(default_factory=list)


class PaperRecord(BaseContract):
    """E2 -> all."""

    paper_id: str
    doi: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None
    s2_id: str | None = None
    title: str
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    first_version_date: date | None = None
    published_date: date | None = None
    date_source: str | None = None
    version_links: list[str] = Field(default_factory=list)
    retraction_status: str | None = None
    oa_pdf_url: str | None = None
    license: str | None = None


class PaperRole(BaseContract):
    """E2 -> E4, E5, E6."""

    run_id: str
    paper_id: str
    role: PaperRoleValue
    reason: str


class Document(BaseContract):
    """E2 -> E4."""

    document_id: str
    paper_id: str
    sha256: str
    parser: str
    parser_version: str
    has_full_text: bool
    parse_status: str
    warnings: list[str] = Field(default_factory=list)


class Chunk(BaseContract):
    """E2 -> E4, E5, E6."""

    chunk_id: str
    document_id: str
    paper_id: str
    section: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    char_start: int
    char_end: int
    text: str
    chunker_version: str


class RetrievalHit(BaseContract):
    """E2 -> E5, E6."""

    chunk_id: str
    paper_id: str
    channel: RetrievalChannel
    bm25: float | None = None
    dense: float | None = None
    rrf_rank: int | None = None
    rerank_score: float | None = None
    query_id: str


class EvidenceRecord(BaseContract):
    """E4 -> E5, E6, E8."""

    evidence_id: str
    paper_id: str
    chunk_id: str
    evidence_type: EvidenceType
    quote: str
    char_start: int
    char_end: int
    quote_verified: bool
    abstract_only: bool
    rationale: str | None = None  # implicit gaps only
    extractor_version: str
    confidence: float


class GapObject(BaseContract):
    """E5 -> E6, E8."""

    gap_id: str
    statement: str
    evidence_ids: list[str] = Field(default_factory=list)
    source_paper_ids: list[str] = Field(default_factory=list)
    t0: date | None = None
    specificity_ok: bool
    corroboration_count: int
    eligible: bool
    eligibility_reason: str | None = None
    parent_gap_id: str | None = None  # for residuals
    version: int


class ClosureCondition(BaseContract):
    """E5 -> E5, E6."""

    condition_id: str
    gap_id: str
    text: str
    scope: str | None = None
    setting: str | None = None
    metric: str | None = None
    comparison: str | None = None
    or_group: str | None = None
    required: bool
    review_state: ConditionReview
    frozen_at: datetime | None = None
    version: int


class ConditionAssessment(BaseContract):
    """E5 -> E8."""

    condition_id: str
    as_of: date
    state: ConditionState
    adequacy: EvidenceAdequacy
    evidence_strength: EvidenceStrength
    support_ids: list[str] = Field(default_factory=list)
    counter_ids: list[str] = Field(default_factory=list)
    nli_scores: dict[str, float] = Field(default_factory=dict)
    reason_codes: list[str] = Field(default_factory=list)
    rule_version: str


class GapVerdict(BaseContract):
    """E5 -> E6, E8."""

    gap_id: str
    as_of: date
    status: GapStatus
    invalid_at_source: bool
    assessment_ids: list[str] = Field(default_factory=list)
    residual_gap_id: str | None = None
    search_rounds: int
    coverage_notes: str | None = None
    rule_version: str


class ClaimAssessment(BaseContract):
    """E6 -> E8."""

    claim_id: str
    anticipation: Anticipation
    anticipating_paper_ids: list[str] = Field(default_factory=list)
    gap_alignment: GapAlignment
    aligned_condition_ids: list[str] = Field(default_factory=list)
    gap_outcome: GapOutcome
    closest_work_ids: list[str] = Field(default_factory=list)
    search_scope: str | None = None


class FeasibilityProfile(BaseContract):
    """E7 -> E8. One rating and rationale per dimension."""

    claim_id: str
    ratings: dict[str, FeasibilityDimensionRating] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)


class Report(BaseContract):
    """E8 -> API, UI."""

    run_id: str
    report_id: str
    sections: list[dict[str, Any]] = Field(default_factory=list)
    citation_checks: list[dict[str, Any]] = Field(default_factory=list)
    wording_violations: list[str] = Field(default_factory=list)
    export_paths: list[str] = Field(default_factory=list)
