"""E8 report (deterministic). Export is blocked when any check fails, including when any
record is a mock output: mocks are excluded from reports (CLAUDE.md 5.2 rule 5)."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from contracts import (
    BaseContract,
    ClaimAssessment,
    ClosureCondition,
    EvidenceRecord,
    GapObject,
    GapVerdict,
    Report,
)
from core.provenance import report_id
from engines.common import EngineContext

ENGINE = "e8_report"
VERSION = "0.1.0-stub"
BANNED_WORDS = re.compile(r"\b(novel|novelty|proven|first)\b", re.I)


@dataclass(frozen=True)
class ReportResult:
    report: Report
    export_allowed: bool
    message: str


def lint_wording(texts: Sequence[str]) -> list[str]:
    violations = [f"banned word {m.group(0)!r} in: {t}" for t in texts
                  for m in BANNED_WORDS.finditer(t)]
    return violations


def build_report(ctx: EngineContext, records: Sequence[BaseContract],
                 gaps: Sequence[GapObject], conditions: Sequence[ClosureCondition],
                 final_verdicts: Sequence[GapVerdict], evidence: Mapping[str, EvidenceRecord],
                 claims: Sequence[ClaimAssessment], landscape: Mapping[str, Any]) -> ReportResult:
    verdict_by_gap = {v.gap_id: v for v in final_verdicts}
    generated: list[str] = []
    gap_items = []
    cited: list[str] = []
    for gap in gaps:
        verdict = verdict_by_gap[gap.gap_id]
        line = (f"Gap {gap.gap_id}: status {verdict.status} as of {verdict.as_of} after "
                f"{verdict.search_rounds} targeted search round(s).")
        generated.append(line)
        cited += gap.evidence_ids
        gap_items.append({
            "gap_id": gap.gap_id, "status": verdict.status, "summary": line,
            "source_quotes": [{"evidence_id": e, "quote": evidence[e].quote}
                              for e in gap.evidence_ids],
            "conditions": [c.text for c in conditions if c.gap_id == gap.gap_id],
            "coverage": verdict.coverage_notes,
        })
    claim_items = [{"claim_id": c.claim_id, "anticipation": c.anticipation,
                    "gap_alignment": c.gap_alignment, "gap_outcome": c.gap_outcome,
                    "search_scope": c.search_scope} for c in claims]
    citation_checks = [{"evidence_id": e, "quote_verified": evidence[e].quote_verified}
                       for e in dict.fromkeys(cited)]
    violations = lint_wording(generated)

    mock_count = sum(r.is_mock for r in records)
    problems = []
    if mock_count:
        problems.append(f"{mock_count} of the {len(records)} records behind this report are "
                        "mock outputs (is_mock=true); mock outputs are excluded from reports "
                        "and evaluation")
    unverified = [c["evidence_id"] for c in citation_checks if not c["quote_verified"]]
    if unverified:
        problems.append(f"{len(unverified)} cited quote(s) are not verified")
    if violations:
        problems.append(f"{len(violations)} wording violation(s)")
    allowed = not problems
    message = "Export allowed." if allowed else "Export refused: " + "; ".join(problems) + "."

    report = Report(
        report_id=report_id(ctx.run_id),
        sections=[
            {"title": "Gap verdicts", "items": gap_items},
            {"title": "Idea assessment", "items": claim_items},
            {"title": "Landscape and coverage", "items": [dict(landscape)]},
            {"title": "Export", "items": [{"allowed": allowed, "message": message}]},
        ],
        citation_checks=citation_checks, wording_violations=violations,
        export_paths=[], **ctx.prov(ENGINE, VERSION, stub=True))
    return ReportResult(report, allowed, message)
