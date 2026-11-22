"""Contract model tests. See docs/PLAN.md section 9, Phase 0 "Done when":
invalid enum values are rejected."""

from datetime import date, datetime

import pytest
from pydantic import ValidationError

from contracts.models import (
    Chunk,
    ClaimAssessment,
    ClosureCondition,
    ConditionAssessment,
    Document,
    EvidenceRecord,
    FeasibilityDimensionRating,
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

NOW = datetime(2026, 11, 22, 12, 0, 0)
TODAY = date(2026, 11, 22)


def test_run_context_valid():
    rc = RunContext(
        run_id="R-01J",
        created_at=NOW,
        producer="orchestrator@1.0",
        as_of_date=TODAY,
        corpus_snapshot_id="snap-1",
        config_hash="abc123",
    )
    assert rc.run_id == "R-01J"
    assert rc.is_mock is False


def test_run_context_missing_required_field_fails():
    with pytest.raises(ValidationError):
        RunContext(  # type: ignore[call-arg]  # deliberately missing as_of_date
            run_id="R-01J",
            created_at=NOW,
            producer="orchestrator@1.0",
            corpus_snapshot_id="snap-1",
            config_hash="abc123",
        )  # missing as_of_date


def test_idea_profile_valid_with_nested_claims():
    idea = IdeaProfile(
        run_id="R-01J",
        created_at=NOW,
        producer="e1_idea@1.0",
        idea_id="idea-1",
        text="An idea about retrieval-augmented generation.",
        claims=[{"claim_id": "c1", "text": "claim text", "facets": ["facet-a"]}],
        target_problems=["problem-1"],
        domain_labels=[{"label": "nlp", "confidence": 0.9}],
        ambiguity_flags=[],
    )
    assert idea.claims[0].claim_id == "c1"
    assert idea.domain_labels[0].confidence == 0.9


def test_paper_record_valid_minimal():
    paper = PaperRecord(
        created_at=NOW,
        producer="e2_corpus@1.0",
        paper_id="P-0123456789abcdef",
        title="Some Paper Title",
    )
    assert paper.doi is None


def test_paper_role_invalid_enum_value_fails():
    with pytest.raises(ValidationError):
        PaperRole(
            run_id="R-01J",
            created_at=NOW,
            producer="e2_corpus@1.0",
            paper_id="P-0123456789abcdef",
            role="MAIN_CHARACTER",  # not a valid PaperRole value
            reason="because",
        )


def test_paper_role_valid():
    role = PaperRole(
        run_id="R-01J",
        created_at=NOW,
        producer="e2_corpus@1.0",
        paper_id="P-0123456789abcdef",
        role="COMPETITOR",
        reason="direct competitor",
    )
    assert role.role == "COMPETITOR"


def test_document_valid():
    doc = Document(
        created_at=NOW,
        producer="e2_corpus@1.0",
        document_id="D-0123456789abcdef",
        paper_id="P-0123456789abcdef",
        sha256="0" * 64,
        parser="pymupdf",
        parser_version="1.0",
        has_full_text=True,
        parse_status="ok",
    )
    assert doc.warnings == []


def test_chunk_valid():
    chunk = Chunk(
        created_at=NOW,
        producer="e2_corpus@1.0",
        chunk_id="C-0123456789abcdef",
        document_id="D-0123456789abcdef",
        paper_id="P-0123456789abcdef",
        char_start=0,
        char_end=100,
        text="chunk text",
        chunker_version="1.0",
    )
    assert chunk.section is None


def test_retrieval_hit_invalid_channel_fails():
    with pytest.raises(ValidationError):
        RetrievalHit(
            created_at=NOW,
            producer="e2_corpus@1.0",
            chunk_id="C-0123456789abcdef",
            paper_id="P-0123456789abcdef",
            channel="telepathy",
            query_id="q1",
        )


def test_evidence_record_valid_and_invalid_type():
    ev = EvidenceRecord(
        created_at=NOW,
        producer="e4_evidence@1.0",
        evidence_id="E-0123456789abcdef",
        paper_id="P-0123456789abcdef",
        chunk_id="C-0123456789abcdef",
        evidence_type="FUTURE_WORK",
        quote="we leave this to future work",
        char_start=0,
        char_end=30,
        quote_verified=True,
        abstract_only=False,
        extractor_version="1.0",
        confidence=0.8,
    )
    assert ev.evidence_type == "FUTURE_WORK"

    with pytest.raises(ValidationError):
        EvidenceRecord(
            created_at=NOW,
            producer="e4_evidence@1.0",
            evidence_id="E-0123456789abcdef",
            paper_id="P-0123456789abcdef",
            chunk_id="C-0123456789abcdef",
            evidence_type="SPECULATION",  # invalid
            quote="we leave this to future work",
            char_start=0,
            char_end=30,
            quote_verified=True,
            abstract_only=False,
            extractor_version="1.0",
            confidence=0.8,
        )


def test_gap_object_valid():
    gap = GapObject(
        run_id="R-01J",
        created_at=NOW,
        producer="e5_verify@1.0",
        gap_id="G-0123456789abcdef",
        statement="no method handles X",
        evidence_ids=["E-1", "E-2"],
        source_paper_ids=["P-1"],
        specificity_ok=True,
        corroboration_count=2,
        eligible=True,
        version=1,
    )
    assert gap.parent_gap_id is None


def test_closure_condition_invalid_review_state_fails():
    with pytest.raises(ValidationError):
        ClosureCondition(
            created_at=NOW,
            producer="e5_verify@1.0",
            condition_id="K-0123456789abcdef",
            gap_id="G-0123456789abcdef",
            text="must show X on Y",
            required=True,
            review_state="APPROVED",  # invalid
            version=1,
        )


def test_condition_assessment_valid():
    assessment = ConditionAssessment(
        created_at=NOW,
        producer="e5_verify@1.0",
        condition_id="K-0123456789abcdef",
        as_of=TODAY,
        state="MET",
        adequacy="STRONG",
        evidence_strength="DEMONSTRATED",
        rule_version="1.0",
    )
    assert assessment.state == "MET"


def test_gap_verdict_invalid_status_fails():
    with pytest.raises(ValidationError):
        GapVerdict(
            created_at=NOW,
            producer="e5_verify@1.0",
            gap_id="G-0123456789abcdef",
            as_of=TODAY,
            status="RESOLVED",  # retired term, must fail (docs/DECISIONS.md D-025)
            invalid_at_source=False,
            search_rounds=0,
            rule_version="1.0",
        )


def test_gap_verdict_valid():
    verdict = GapVerdict(
        created_at=NOW,
        producer="e5_verify@1.0",
        gap_id="G-0123456789abcdef",
        as_of=TODAY,
        status="UNDETERMINED",
        invalid_at_source=False,
        search_rounds=1,
        rule_version="1.0",
    )
    assert verdict.status == "UNDETERMINED"


def test_claim_assessment_valid():
    ca = ClaimAssessment(
        run_id="R-01J",
        created_at=NOW,
        producer="e6_align@1.0",
        claim_id="c1",
        anticipation="NONE_FOUND_IN_SCOPE",
        gap_alignment="NONE_FOUND",
        gap_outcome="UNANCHORED",
    )
    assert ca.anticipating_paper_ids == []


def test_feasibility_profile_valid():
    profile = FeasibilityProfile(
        run_id="R-01J",
        created_at=NOW,
        producer="e7_feasibility@1.0",
        claim_id="c1",
        ratings={"data": FeasibilityDimensionRating(rating="MODERATE",
                                                    rationale="some public data exists")},
    )
    assert profile.ratings["data"].rating == "MODERATE"


def test_report_valid():
    report = Report(
        run_id="R-01J",
        created_at=NOW,
        producer="e8_report@1.0",
        report_id="report-1",
        sections=[{"title": "Summary", "body": "..."}],
    )
    assert report.wording_violations == []


def test_is_mock_flag_defaults_false():
    paper = PaperRecord(created_at=NOW, producer="e2_corpus@1.0", paper_id="P-1", title="t")
    assert paper.is_mock is False


def test_extra_field_rejected():
    with pytest.raises(ValidationError):
        PaperRecord(  # type: ignore[call-arg]  # deliberately passes an unknown field
            created_at=NOW,
            producer="e2_corpus@1.0",
            paper_id="P-1",
            title="t",
            unexpected_field="nope",
        )
