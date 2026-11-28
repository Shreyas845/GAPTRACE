"""LangGraph state. `records` accumulates every contract object any node produces."""

import operator
from typing import Annotated, Any, TypedDict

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


class RunState(TypedDict, total=False):
    run: RunContext
    idea_text: str
    idea: IdeaProfile
    e1_queries: list[str]
    e1_method: str
    e1_failure: str | None
    e4_stats: dict[str, Any]
    papers: dict[str, PaperRecord]
    roles: list[PaperRole]
    documents: dict[str, Document]
    chunks: dict[str, Chunk]
    hits: list[RetrievalHit]
    evidence: dict[str, EvidenceRecord]
    extracted: set[tuple[str, str]]
    gaps: list[GapObject]
    conditions: list[ClosureCondition]
    condition_sets: list[Any]
    incomplete_gaps: dict[str, str]
    query_conditions: dict[str, str]
    closure_round: int
    assessments: list[ConditionAssessment]
    verdicts: list[GapVerdict]
    landscape: dict[str, Any]
    claim_assessments: list[ClaimAssessment]
    feasibility: list[FeasibilityProfile]
    report: Report
    export_allowed: bool
    export_message: str
    records: Annotated[list[BaseContract], operator.add]
