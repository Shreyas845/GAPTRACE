"""One table per contract in docs/PLAN.md section 4.1, plus `runs`.

Column names equal contract field names so records round-trip without a mapping layer.
"""

from datetime import date, datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, Date, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from contracts import (
    BaseContract,
    Chunk,
    ClaimAssessment,
    ClosureCondition,
    ConditionAssessment,
    Document,
    EvidenceRecord,
    FeasibilityProfile,
    GapObject,
    GapVerdict,
    IdeaProfile,
    PaperRecord,
    PaperRole,
    Report,
    RetrievalHit,
    RunContext,
)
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
    RetrievalChannel,
)
from contracts.enums import (
    PaperRole as PaperRoleValue,
)
from core.config import get_settings
from core.db.base import AppendOnlyMixin, Base, ProvenanceMixin, enum_check

EMBEDDING_DIM = get_settings().embedding_dim


def json_list() -> Mapped[list[Any]]:
    return mapped_column(JSONB, nullable=False, default=list)


class RunRow(Base):
    """One row per workflow run (section 5.2 rule 11). Updated when the run finishes."""

    __tablename__ = "runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    profile: Mapped[str] = mapped_column(String(16), nullable=False)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False)
    corpus_snapshot_id: Mapped[str] = mapped_column(String(128), nullable=False)
    config_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    model_ids: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    prompt_versions: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    summary: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    is_mock: Mapped[bool] = mapped_column(Boolean, nullable=False)


class RunContextRow(ProvenanceMixin, Base):
    __tablename__ = "run_contexts"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False)
    corpus_snapshot_id: Mapped[str] = mapped_column(String(128), nullable=False)
    config_hash: Mapped[str] = mapped_column(String(64), nullable=False)


class IdeaProfileRow(ProvenanceMixin, Base):
    __tablename__ = "idea_profiles"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    idea_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    constraints: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    claims: Mapped[list[Any]] = json_list()
    target_problems: Mapped[list[Any]] = json_list()
    domain_labels: Mapped[list[Any]] = json_list()
    ambiguity_flags: Mapped[list[Any]] = json_list()


class PaperRecordRow(ProvenanceMixin, Base):
    __tablename__ = "paper_records"

    paper_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    doi: Mapped[str | None] = mapped_column(String(256), index=True)
    arxiv_id: Mapped[str | None] = mapped_column(String(64), index=True)
    openalex_id: Mapped[str | None] = mapped_column(String(64))
    s2_id: Mapped[str | None] = mapped_column(String(64))
    title: Mapped[str] = mapped_column(Text, nullable=False)
    authors: Mapped[list[Any]] = json_list()
    venue: Mapped[str | None] = mapped_column(Text)
    first_version_date: Mapped[date | None] = mapped_column(Date)
    published_date: Mapped[date | None] = mapped_column(Date)
    date_source: Mapped[str | None] = mapped_column(String(64))
    version_links: Mapped[list[Any]] = json_list()
    retraction_status: Mapped[str | None] = mapped_column(String(64))
    oa_pdf_url: Mapped[str | None] = mapped_column(Text)
    license: Mapped[str | None] = mapped_column(String(128))


class PaperRoleRow(ProvenanceMixin, Base):
    __tablename__ = "paper_roles"
    __table_args__ = (enum_check("role", PaperRoleValue),)

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    paper_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    role: Mapped[str] = mapped_column(String(32), primary_key=True)
    reason: Mapped[str] = mapped_column(Text, nullable=False)


class DocumentRow(ProvenanceMixin, Base):
    __tablename__ = "documents"

    document_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    paper_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    parser: Mapped[str] = mapped_column(String(64), nullable=False)
    parser_version: Mapped[str] = mapped_column(String(32), nullable=False)
    has_full_text: Mapped[bool] = mapped_column(Boolean, nullable=False)
    parse_status: Mapped[str] = mapped_column(String(32), nullable=False)
    warnings: Mapped[list[Any]] = json_list()


class ChunkRow(ProvenanceMixin, Base):
    __tablename__ = "chunks"

    chunk_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    paper_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    section: Mapped[str | None] = mapped_column(Text)
    page_start: Mapped[int | None] = mapped_column(Integer)
    page_end: Mapped[int | None] = mapped_column(Integer)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    chunker_version: Mapped[str] = mapped_column(String(32), nullable=False)
    embedding: Mapped[Any | None] = mapped_column(Vector(EMBEDDING_DIM))
    # Not a contract field: which parse of the document (document_texts) the offsets index.
    parser_version: Mapped[str | None] = mapped_column(String(64))

    __table_args__ = (
        Index("ix_chunks_embedding_hnsw", "embedding", postgresql_using="hnsw",
              postgresql_with={"m": 16, "ef_construction": 64},
              postgresql_ops={"embedding": "vector_cosine_ops"}),
    )


class RetrievalHitRow(ProvenanceMixin, Base):
    __tablename__ = "retrieval_hits"
    __table_args__ = (enum_check("channel", RetrievalChannel),)

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    query_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    chunk_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    channel: Mapped[str] = mapped_column(String(16), primary_key=True)
    paper_id: Mapped[str] = mapped_column(String(64), nullable=False)
    bm25: Mapped[float | None] = mapped_column(Float)
    dense: Mapped[float | None] = mapped_column(Float)
    rrf_rank: Mapped[int | None] = mapped_column(Integer)
    rerank_score: Mapped[float | None] = mapped_column(Float)


class EvidenceRecordRow(ProvenanceMixin, Base):
    __tablename__ = "evidence_records"
    __table_args__ = (enum_check("evidence_type", EvidenceType),)

    evidence_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    paper_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    chunk_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    evidence_type: Mapped[str] = mapped_column(String(32), nullable=False)
    quote: Mapped[str] = mapped_column(Text, nullable=False)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)
    quote_verified: Mapped[bool] = mapped_column(Boolean, nullable=False)
    abstract_only: Mapped[bool] = mapped_column(Boolean, nullable=False)
    rationale: Mapped[str | None] = mapped_column(Text)
    extractor_version: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    # Internal, not in the contract (D-137): the quote matched only with case folded.
    case_folded: Mapped[bool | None] = mapped_column(Boolean)


class GapObjectRow(ProvenanceMixin, Base):
    __tablename__ = "gap_objects"

    gap_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    statement: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_ids: Mapped[list[Any]] = json_list()
    source_paper_ids: Mapped[list[Any]] = json_list()
    t0: Mapped[date | None] = mapped_column(Date)
    specificity_ok: Mapped[bool] = mapped_column(Boolean, nullable=False)
    corroboration_count: Mapped[int] = mapped_column(Integer, nullable=False)
    eligible: Mapped[bool] = mapped_column(Boolean, nullable=False)
    eligibility_reason: Mapped[str | None] = mapped_column(Text)
    parent_gap_id: Mapped[str | None] = mapped_column(String(64))


class ClosureConditionRow(ProvenanceMixin, Base):
    """Append-only (Addendum 4 D4): a frozen condition is never edited; a change is a new
    version with a new condition_id. `record_hash` makes re-inserting it a no-op."""

    __tablename__ = "closure_conditions"
    __table_args__ = (enum_check("review_state", ConditionReview),)
    __append_only__ = True

    condition_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    gap_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    scope: Mapped[str | None] = mapped_column(Text)
    setting: Mapped[str | None] = mapped_column(Text)
    metric: Mapped[str | None] = mapped_column(Text)
    comparison: Mapped[str | None] = mapped_column(Text)
    or_group: Mapped[str | None] = mapped_column(String(64))
    required: Mapped[bool] = mapped_column(Boolean, nullable=False)
    review_state: Mapped[str] = mapped_column(String(16), nullable=False)
    frozen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    record_hash: Mapped[str | None] = mapped_column(String(64), unique=True)


class ConditionAssessmentRow(AppendOnlyMixin, ProvenanceMixin, Base):
    __tablename__ = "condition_assessments"
    __table_args__ = (
        enum_check("state", ConditionState),
        enum_check("adequacy", EvidenceAdequacy),
        enum_check("evidence_strength", EvidenceStrength),
    )

    condition_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    as_of: Mapped[date] = mapped_column(Date, nullable=False)
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    adequacy: Mapped[str] = mapped_column(String(16), nullable=False)
    evidence_strength: Mapped[str] = mapped_column(String(16), nullable=False)
    support_ids: Mapped[list[Any]] = json_list()
    counter_ids: Mapped[list[Any]] = json_list()
    nli_scores: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    reason_codes: Mapped[list[Any]] = json_list()
    rule_version: Mapped[str] = mapped_column(String(32), nullable=False)


class GapVerdictRow(AppendOnlyMixin, ProvenanceMixin, Base):
    __tablename__ = "gap_verdicts"
    __table_args__ = (enum_check("status", GapStatus),)

    gap_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    as_of: Mapped[date] = mapped_column(Date, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    invalid_at_source: Mapped[bool] = mapped_column(Boolean, nullable=False)
    assessment_ids: Mapped[list[Any]] = json_list()
    residual_gap_id: Mapped[str | None] = mapped_column(String(64))
    search_rounds: Mapped[int] = mapped_column(Integer, nullable=False)
    coverage_notes: Mapped[str | None] = mapped_column(Text)
    rule_version: Mapped[str] = mapped_column(String(32), nullable=False)


class ClaimAssessmentRow(AppendOnlyMixin, ProvenanceMixin, Base):
    __tablename__ = "claim_assessments"
    __table_args__ = (
        enum_check("anticipation", Anticipation),
        enum_check("gap_alignment", GapAlignment),
        enum_check("gap_outcome", GapOutcome),
    )

    claim_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    anticipation: Mapped[str] = mapped_column(String(32), nullable=False)
    anticipating_paper_ids: Mapped[list[Any]] = json_list()
    gap_alignment: Mapped[str] = mapped_column(String(16), nullable=False)
    aligned_condition_ids: Mapped[list[Any]] = json_list()
    gap_outcome: Mapped[str] = mapped_column(String(32), nullable=False)
    closest_work_ids: Mapped[list[Any]] = json_list()
    search_scope: Mapped[str | None] = mapped_column(Text)


class FeasibilityProfileRow(AppendOnlyMixin, ProvenanceMixin, Base):
    __tablename__ = "feasibility_profiles"

    claim_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    ratings: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    evidence_ids: Mapped[list[Any]] = json_list()


class ReportRow(ProvenanceMixin, Base):
    __tablename__ = "reports"

    report_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    sections: Mapped[list[Any]] = json_list()
    citation_checks: Mapped[list[Any]] = json_list()
    wording_violations: Mapped[list[Any]] = json_list()
    export_paths: Mapped[list[Any]] = json_list()


CONTRACT_MODELS: dict[type[BaseContract], type[Base]] = {
    RunContext: RunContextRow,
    IdeaProfile: IdeaProfileRow,
    PaperRecord: PaperRecordRow,
    PaperRole: PaperRoleRow,
    Document: DocumentRow,
    Chunk: ChunkRow,
    RetrievalHit: RetrievalHitRow,
    EvidenceRecord: EvidenceRecordRow,
    GapObject: GapObjectRow,
    ClosureCondition: ClosureConditionRow,
    ConditionAssessment: ConditionAssessmentRow,
    GapVerdict: GapVerdictRow,
    ClaimAssessment: ClaimAssessmentRow,
    FeasibilityProfile: FeasibilityProfileRow,
    Report: ReportRow,
}

APPEND_ONLY_TABLES = frozenset(
    m.__tablename__ for m in CONTRACT_MODELS.values() if getattr(m, "__append_only__", False))


# --- Internal tables (not contracts; DECISIONS D-074) ---------------------------------------


class DocumentTextRow(ProvenanceMixin, Base):
    """The immutable canonical text of a parsed document (B6). Never updated or deleted."""

    __tablename__ = "document_texts"
    __append_only__ = True

    document_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    parser_version: Mapped[str] = mapped_column(String(64), primary_key=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    char_count: Mapped[int] = mapped_column(Integer, nullable=False)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False)
    spans: Mapped[list[Any]] = json_list()
    parser: Mapped[str] = mapped_column(String(64), nullable=False)


class DocumentParseRow(ProvenanceMixin, Base):
    """Outcome of one parser version on one document (D-096). Documents keep the contract
    row from their first parse; later parser versions add rows here, never updates."""

    __tablename__ = "document_parses"
    __append_only__ = True

    document_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    parser_version: Mapped[str] = mapped_column(String(64), primary_key=True)
    parser: Mapped[str] = mapped_column(String(64), nullable=False)
    parse_status: Mapped[str] = mapped_column(String(32), nullable=False)
    has_full_text: Mapped[bool] = mapped_column(Boolean, nullable=False)
    warnings: Mapped[list[Any]] = json_list()


class PaperMetadataRow(ProvenanceMixin, Base):
    """Provider IDs, raw provider records, per-provider citation counts and flags (B4, B5)."""

    __tablename__ = "paper_metadata"

    paper_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    provider_ids: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    citation_counts: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    publication_status: Mapped[str | None] = mapped_column(String(16))
    date_suspect: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    date_note: Mapped[str | None] = mapped_column(Text)
    retraction_sources: Mapped[list[Any]] = json_list()
    oa_locations: Mapped[list[Any]] = json_list()
    abstract: Mapped[str | None] = mapped_column(Text)
    raw: Mapped[list[Any]] = json_list()


class PdfAcquisitionRow(ProvenanceMixin, Base):
    """One attempt to fetch an open-access PDF, with B3 provenance."""

    __tablename__ = "pdf_acquisitions"

    paper_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    pdf_url: Mapped[str] = mapped_column(Text, primary_key=True)
    landing_url: Mapped[str | None] = mapped_column(Text)
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    version_type: Mapped[str | None] = mapped_column(String(32))
    license: Mapped[str | None] = mapped_column(String(128))
    access_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    http_status: Mapped[int | None] = mapped_column(Integer)
    content_type: Mapped[str | None] = mapped_column(String(128))
    sha256: Mapped[str | None] = mapped_column(String(64))
    document_id: Mapped[str | None] = mapped_column(String(64), index=True)
    byte_count: Mapped[int | None] = mapped_column(Integer)
    file_path: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)


class CitationEdgeRow(ProvenanceMixin, Base):
    """A citing paper of a cited paper, with contexts and date provenance (B5, B7)."""

    __tablename__ = "citation_edges"

    cited_paper_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    citing_paper_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    citing_date: Mapped[date | None] = mapped_column(Date)
    date_source: Mapped[str | None] = mapped_column(String(64))
    date_suspect: Mapped[bool] = mapped_column(Boolean, nullable=False)
    date_note: Mapped[str | None] = mapped_column(Text)
    has_contexts: Mapped[bool] = mapped_column(Boolean, nullable=False)
    contexts_available: Mapped[bool] = mapped_column(Boolean, nullable=False,
                                                     server_default="true")
    contexts: Mapped[list[Any]] = json_list()
    intents: Mapped[list[Any]] = json_list()
    is_influential: Mapped[bool] = mapped_column(Boolean, nullable=False)
    context_document_id: Mapped[str | None] = mapped_column(String(64))
    context_chunk_ids: Mapped[list[Any]] = json_list()


class SnapshotRow(ProvenanceMixin, Base):
    __tablename__ = "snapshots"

    snapshot_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    domain: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    snapshot_as_of: Mapped[date] = mapped_column(Date, nullable=False)
    profile: Mapped[str] = mapped_column(String(16), nullable=False)
    config_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    paper_count: Mapped[int] = mapped_column(Integer, nullable=False)
    manifest: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    bm25_path: Mapped[str | None] = mapped_column(Text)


class SnapshotPaperRow(Base):
    __tablename__ = "snapshot_papers"

    snapshot_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    paper_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    forced: Mapped[bool] = mapped_column(Boolean, nullable=False)
    relevance: Mapped[float | None] = mapped_column(Float)


class PaperAvailableDateRow(Base):
    """available_date per paper and resolver version (Addendum 4 D2, D-124). Append-only:
    a new resolver version adds rows; stored paper records are never rewritten."""

    __tablename__ = "paper_available_dates"
    __append_only__ = True

    paper_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    resolver_version: Mapped[str] = mapped_column(String(32), primary_key=True)
    available_date: Mapped[date | None] = mapped_column(Date)
    source: Mapped[str | None] = mapped_column(String(64))
    date_suspect: Mapped[bool] = mapped_column(Boolean, nullable=False)
    candidates: Mapped[list[Any]] = json_list()
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)


class ConditionSetRow(Base):
    """One freeze of a gap's conditions (Addendum 4 D4/D5): the frozen condition IDs, their
    content hash and the outcome (`frozen` or `conditions_not_formed`). Append-only; the
    newest set of a gap is its current one."""

    __tablename__ = "condition_sets"
    __append_only__ = True

    set_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    gap_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    condition_ids: Mapped[list[Any]] = json_list()
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    outcome: Mapped[str] = mapped_column(String(32), nullable=False)
    rule_version: Mapped[str] = mapped_column(String(32), nullable=False)
    generator: Mapped[str | None] = mapped_column(String(128))
    critic: Mapped[str | None] = mapped_column(String(128))
    attempts: Mapped[int] = mapped_column(Integer, nullable=False)
    frozen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    is_mock: Mapped[bool] = mapped_column(Boolean, nullable=False)


class VerdictDetailRow(Base):
    """Everything a verdict rests on (Addendum 5 V7) that the frozen contracts do not hold:
    t0, rules and thresholds hash, model IDs, prompt versions, pool and coverage record, and
    per condition the evidence with quotes and offsets, contradicting evidence and reason
    codes. Incomplete runs (V10) are stored here too, with no verdict. Append-only."""

    __tablename__ = "verdict_details"
    __append_only__ = True

    detail_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    gap_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    as_of: Mapped[date] = mapped_column(Date, nullable=False)
    status: Mapped[str | None] = mapped_column(String(32))
    incomplete: Mapped[bool] = mapped_column(Boolean, nullable=False)
    pool_id: Mapped[str | None] = mapped_column(String(32))
    profile: Mapped[str] = mapped_column(String(16), nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    is_mock: Mapped[bool] = mapped_column(Boolean, nullable=False)


class AssessmentDetailRow(Base):
    """E6 and E7 records the frozen contracts cannot hold (D-163, D-170): the internal
    label (E6 UNDETERMINED included), reason codes, rules version, features, cited quotes
    with offsets, and E7's labelled items. One row per claim (E6) or idea (E7) per run.
    Append-only."""

    __tablename__ = "assessment_details"
    __append_only__ = True

    detail_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    engine: Mapped[str] = mapped_column(String(32), nullable=False)
    subject_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    label: Mapped[str | None] = mapped_column(String(40))
    rules_version: Mapped[str | None] = mapped_column(String(32))
    details: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    is_mock: Mapped[bool] = mapped_column(Boolean, nullable=False)


class GapPoolRow(Base):
    """A closure-candidate pool for one gap up to `as_of_max` (Addendum 4 D6). Append-only."""

    __tablename__ = "gap_pools"
    __append_only__ = True

    pool_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    gap_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    as_of_max: Mapped[date] = mapped_column(Date, nullable=False)
    window_start: Mapped[date | None] = mapped_column(Date)
    profile: Mapped[str] = mapped_column(String(16), nullable=False)
    condition_ids: Mapped[list[Any]] = json_list()
    coverage: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    chunker_version: Mapped[str] = mapped_column(String(64), nullable=False)
    date_resolver_version: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    is_mock: Mapped[bool] = mapped_column(Boolean, nullable=False)


class GapPoolPaperRow(Base):
    """One candidate of a gap pool: where it came from, its rank and whether it was kept."""

    __tablename__ = "gap_pool_papers"
    __append_only__ = True

    pool_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    paper_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    sources: Mapped[list[Any]] = json_list()
    rank: Mapped[int | None] = mapped_column(Integer)
    score: Mapped[float | None] = mapped_column(Float)
    selected: Mapped[bool] = mapped_column(Boolean, nullable=False)
    available_date: Mapped[date | None] = mapped_column(Date)
    date_suspect: Mapped[bool] = mapped_column(Boolean, nullable=False)
    abstract_only: Mapped[bool | None] = mapped_column(Boolean)
    document_id: Mapped[str | None] = mapped_column(String(64))


class PoolRankingRow(Base):
    """The ranked passages of one closure pool, condition and as-of date (D-186): the dense
    candidate IDs in order, then the top `k` after the cross-encoder with their scores. A
    later run of the same key reads this instead of ranking again, so a replay sends the same
    prompts whatever else the corpus gained. Append-only."""

    __tablename__ = "pool_rankings"
    __append_only__ = True

    ranking_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    pool_id: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    condition_id: Mapped[str] = mapped_column(String(64), nullable=False)
    as_of: Mapped[date] = mapped_column(Date, nullable=False)
    k: Mapped[int] = mapped_column(Integer, nullable=False)
    ranking_version: Mapped[str] = mapped_column(String(32), nullable=False)
    embedder_model: Mapped[str] = mapped_column(String(128), nullable=False)
    reranker_model: Mapped[str] = mapped_column(String(128), nullable=False)
    dense_ids: Mapped[list[Any]] = json_list()
    ranked: Mapped[list[Any]] = json_list()
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    is_mock: Mapped[bool] = mapped_column(Boolean, nullable=False)


IMMUTABLE_INTERNAL_TABLES = frozenset({DocumentTextRow.__tablename__,
                                       DocumentParseRow.__tablename__,
                                       PaperAvailableDateRow.__tablename__,
                                       ConditionSetRow.__tablename__,
                                       VerdictDetailRow.__tablename__,
                                       GapPoolRow.__tablename__,
                                       GapPoolPaperRow.__tablename__,
                                       PoolRankingRow.__tablename__})
