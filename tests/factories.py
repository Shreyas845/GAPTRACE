"""One valid instance of every contract in docs/PLAN.md section 4.1, for tests."""

from collections.abc import Callable
from datetime import UTC, date, datetime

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

RUN_ID = "R-01TESTRUN0000000000000000"
NOW = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)


def prov(engine: str) -> dict[str, object]:
    return {"run_id": RUN_ID, "created_at": NOW, "producer": f"{engine}@0.1.0", "is_mock": True}


def make_run_context() -> RunContext:
    return RunContext(as_of_date=date(2026, 12, 1), corpus_snapshot_id="snap-test",
                      config_hash="c" * 64, **prov("orchestrator"))


def make_idea_profile() -> IdeaProfile:
    return IdeaProfile(
        idea_id="I-0000000000000001", text="Compress retrieved passages before reading.",
        constraints={"compute": "one 8 GB GPU"},
        claims=[{"claim_id": "CL-1", "text": "Compression keeps accuracy.", "facets": ["rag"]}],
        target_problems=["long-context cost"],
        domain_labels=[{"label": "retrieval_augmented_llms", "confidence": 0.9}],
        ambiguity_flags=["no dataset named"], **prov("e1_idea"))


def make_paper_record() -> PaperRecord:
    return PaperRecord(
        paper_id="P-0000000000000001", doi="10.0000/gaptrace.fixture.001", arxiv_id=None,
        title="Fixture paper", authors=["Fixture Author A"], venue="Fixture Workshop",
        first_version_date=date(2021, 5, 1), published_date=date(2021, 6, 1),
        date_source="fixture", version_links=["https://example.org/v1"],
        **prov("e2_corpus"))


def make_paper_role() -> PaperRole:
    return PaperRole(paper_id="P-0000000000000001", role="GAP_SOURCE", reason="discovery",
                     **prov("e2_corpus"))


def make_document() -> Document:
    return Document(document_id="D-0000000000000001", paper_id="P-0000000000000001",
                    sha256="a" * 64, parser="fixture-text", parser_version="0.1",
                    has_full_text=True, parse_status="ok", warnings=["none"],
                    **prov("e2_corpus"))


def make_chunk() -> Chunk:
    return Chunk(chunk_id="C-0000000000000001", document_id="D-0000000000000001",
                 paper_id="P-0000000000000001", section="Limitations", page_start=1,
                 page_end=1, char_start=0, char_end=20, text="A limitation sentence.",
                 chunker_version="0.1", **prov("e2_corpus"))


def make_retrieval_hit() -> RetrievalHit:
    return RetrievalHit(chunk_id="C-0000000000000001", paper_id="P-0000000000000001",
                        channel="hybrid", bm25=1.5, dense=0.42, rrf_rank=1, rerank_score=0.7,
                        query_id="Q-0000000000000001", **prov("e2_corpus"))


def make_evidence_record() -> EvidenceRecord:
    return EvidenceRecord(evidence_id="E-0000000000000001", paper_id="P-0000000000000001",
                          chunk_id="C-0000000000000001", evidence_type="LIMITATION",
                          quote="A limitation sentence.", char_start=0, char_end=22,
                          quote_verified=True, abstract_only=False, extractor_version="0.1",
                          confidence=0.8, **prov("e4_evidence"))


def make_gap_object() -> GapObject:
    return GapObject(gap_id="G-0000000000000001", statement="A limitation sentence.",
                     evidence_ids=["E-0000000000000001"], source_paper_ids=["P-0000000000000001"],
                     t0=date(2021, 6, 1), specificity_ok=True, corroboration_count=1,
                     eligible=True, eligibility_reason="specific", version=1,
                     **prov("e5_verify"))


def make_closure_condition() -> ClosureCondition:
    return ClosureCondition(condition_id="K-0000000000000001", gap_id="G-0000000000000001",
                            text="A later study reports a measured result.", scope="any",
                            metric="accuracy", required=True, review_state="FROZEN",
                            frozen_at=NOW, version=1, **prov("e5_verify"))


def make_condition_assessment() -> ConditionAssessment:
    return ConditionAssessment(condition_id="K-0000000000000001", as_of=date(2026, 12, 1),
                               state="PARTLY_MET", adequacy="WEAK",
                               evidence_strength="DEMONSTRATED", support_ids=["E-1"],
                               counter_ids=["E-2"], nli_scores={"E-1": 0.61},
                               reason_codes=["STUB"], rule_version="0.1",
                               **prov("e5_verify"))


def make_gap_verdict() -> GapVerdict:
    return GapVerdict(gap_id="G-0000000000000001", as_of=date(2026, 12, 1),
                      status="PARTIALLY_ADDRESSED", invalid_at_source=False,
                      assessment_ids=["A-1"], search_rounds=0, coverage_notes="fixture",
                      rule_version="0.1", **prov("e5_verify"))


def make_claim_assessment() -> ClaimAssessment:
    return ClaimAssessment(claim_id="CL-1", anticipation="NONE_FOUND_IN_SCOPE",
                           gap_alignment="DIRECT", aligned_condition_ids=["K-1"],
                           gap_outcome="GROUNDED", closest_work_ids=["P-1"],
                           search_scope="fixture", **prov("e6_align"))


def make_feasibility_profile() -> FeasibilityProfile:
    return FeasibilityProfile(claim_id="CL-1",
                              ratings={"data": {"rating": "mock", "rationale": "fixture"}},
                              evidence_ids=["E-1"], **prov("e7_feasibility"))


def make_report() -> Report:
    return Report(report_id="RP-0000000000000001", sections=[{"title": "Summary", "items": []}],
                  citation_checks=[{"evidence_id": "E-1", "quote_verified": True}],
                  wording_violations=[], export_paths=[], **prov("e8_report"))


ALL_FACTORIES: list[Callable[[], BaseContract]] = [
    make_run_context, make_idea_profile, make_paper_record, make_paper_role, make_document,
    make_chunk, make_retrieval_hit, make_evidence_record, make_gap_object, make_closure_condition,
    make_condition_assessment, make_gap_verdict, make_claim_assessment, make_feasibility_profile,
    make_report,
]
