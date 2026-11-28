"""Phase 4B Part B: the E5 evaluation harness. Gold is read only here (Addendum 4 D1).

Targets (B1): a dev row with a closing paper is run twice with the same frozen conditions,
"before" (closing date minus 1 day; gold taken as OPEN: the closing paper is not yet out)
and "after" (closing date plus 30 days; gold = the row's status_guess). A row whose gold is
OPEN is run once at today. UNSURE rows are not run. Headline metrics exclude ineligible,
incomplete and confidence-1 runs (V10, V12); those are counted and reported separately.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel
from sqlalchemy import Engine, or_, select
from sqlalchemy.orm import Session

from core.config.e5 import E5Thresholds
from core.db.models import PaperRecordRow
from eval.gold_loaders import PaperRef, gold_summary, load_gap_rows

AFTER_MARGIN = timedelta(days=30)
BEFORE_MARGIN = timedelta(days=1)
B1_HYPOTHESIS = "The following limitation has been addressed: {quote}"
STATUSES = ("OPEN", "PARTIALLY_ADDRESSED", "CLOSED", "UNDETERMINED")


class B2Answer(BaseModel):
    status: Literal["OPEN", "PARTIALLY_ADDRESSED", "CLOSED", "UNDETERMINED"]
    reason: str


@dataclass(frozen=True)
class E5Target:
    row_id: str
    kind: str              # before / after / open
    as_of: date
    gold: str              # the expected status at this as_of
    closing: PaperRef | None
    confidence: int
    ai_drafted: bool


@dataclass
class RunRecord:
    target: E5Target
    status: str | None = None
    incomplete: str | None = None
    invalid_at_source: bool = False
    condition_states: list[str] = field(default_factory=list)
    reason_codes: list[str] = field(default_factory=list)
    cited_papers: list[str] = field(default_factory=list)
    recall20: bool | None = None
    attribution: bool | None = None
    quotes: tuple[int, int] = (0, 0)  # (verified, total)
    b1: tuple[str, float] | None = None
    b2: tuple[str, str] | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def group(self) -> str:
        if self.incomplete:
            return "excluded:incomplete"
        if self.invalid_at_source:
            return "excluded:ineligible"
        if self.target.confidence == 1:
            return "confidence_1"
        return "headline"


def e5_targets(gold_dir: Path, today: date) -> tuple[list[E5Target], dict[str, Any]]:
    loaded = load_gap_rows(gold_dir)
    targets: list[E5Target] = []
    unsure: list[str] = []
    no_target: list[str] = []
    for r in loaded.valid:
        ai = "AI_DRAFTED" in r.search_notes
        if r.status_guess == "UNSURE":
            unsure.append(r.row_id)
            continue
        if r.closing_paper is not None and r.closing_paper_date is not None:
            targets.append(E5Target(r.row_id, "after", r.closing_paper_date + AFTER_MARGIN,
                                    r.status_guess, r.closing_paper, r.confidence, ai))
            targets.append(E5Target(r.row_id, "before", r.closing_paper_date - BEFORE_MARGIN,
                                    "OPEN", r.closing_paper, r.confidence, ai))
        elif r.status_guess == "OPEN":
            targets.append(E5Target(r.row_id, "open", today, "OPEN", None, r.confidence, ai))
        else:
            no_target.append(r.row_id)
    summary = gold_summary(loaded.valid, loaded.skipped)
    return targets, {**summary, "unsure_rows": unsure, "rows_without_target": no_target}


def closing_paper_ids(engine: Engine, ref: PaperRef) -> set[str]:
    cond = (or_(PaperRecordRow.arxiv_id == ref.value,
                PaperRecordRow.doi == f"10.48550/arxiv.{ref.value.lower()}")
            if ref.kind == "arxiv" else PaperRecordRow.doi == ref.value)
    with Session(engine) as session:
        return set(session.scalars(select(PaperRecordRow.paper_id).where(cond)))


def score_run(run: RunRecord, closing_ids: set[str],
              text_of: Callable[[str, str], str | None]) -> None:
    """Fill recall@20, attribution and the quote check from the stored details."""
    d = run.details
    best: dict[str, float] = {}
    cited: list[str] = []
    ok = total = 0
    for c in d.get("conditions", []):
        for f in c.get("features", []):
            best[f["paper_id"]] = max(best.get(f["paper_id"], float("-inf")), f["rerank"])
        if c["state"] in ("MET", "PARTLY_MET"):
            cited += [e["paper_id"] for e in c["support"]]
        for e in c["support"]:
            total += 1
            canonical = text_of(e["chunk_id"], e["paper_id"])
            ok += int(canonical is not None
                      and canonical[e["char_start"]:e["char_end"]] == e["quote"])
    run.cited_papers = list(dict.fromkeys(cited))
    run.quotes = (ok, total)
    if run.target.closing is not None and run.target.kind == "after":
        top = sorted(best, key=lambda p: -best[p])[:20]
        run.recall20 = bool(closing_ids & set(top))
        if run.cited_papers:
            run.attribution = bool(closing_ids & set(run.cited_papers))


def _frac(n: int, total: int) -> str:
    return f"{n}/{total} ({100 * n / total:.0f}%)" if total else f"{n}/0 (n/a)"


def _scored(runs: Sequence[RunRecord], status_of: Callable[[RunRecord], str | None]
            ) -> list[tuple[RunRecord, str]]:
    return [(r, s) for r in runs if (s := status_of(r)) is not None]


def false_partial_runs(runs: Sequence[RunRecord], status_of: Callable[[RunRecord], str | None]
                       ) -> list[str]:
    """Runs with PARTIALLY_ADDRESSED where the gold is OPEN (D-160)."""
    return [f"{r.target.row_id} {r.target.kind} {r.target.as_of}"
            for r, s in _scored(runs, status_of)
            if s == "PARTIALLY_ADDRESSED" and r.target.gold == "OPEN"]


def metrics(runs: Sequence[RunRecord], status_of: Callable[[RunRecord], str | None]
            ) -> dict[str, str]:
    """False closure (D-160): CLOSED where the gold is not CLOSED, or on a before run (the
    closing paper is not yet out). PARTIALLY_ADDRESSED never counts as a closure; it is
    reported separately as false PARTIAL (PARTIALLY_ADDRESSED where the gold is OPEN), over
    the gold-OPEN runs."""
    scored = _scored(runs, status_of)
    closed = [r for r, s in scored if s == "CLOSED"]
    false_closed = [r for r in closed if r.target.gold != "CLOSED" or r.target.kind == "before"]
    gold_open = [(r, s) for r, s in scored if r.target.gold == "OPEN"]
    gold_closed = [(r, s) for r, s in scored if r.target.gold == "CLOSED"]
    decided = [(r, s) for r, s in scored if s != "UNDETERMINED"]
    correct = [r for r, s in decided if s == r.target.gold]
    return {
        "runs": str(len(scored)),
        "false_closure_rate": _frac(len(false_closed), len(closed)),
        "false_partial": _frac(sum(s == "PARTIALLY_ADDRESSED" for _, s in gold_open),
                               len(gold_open)),
        "closed_recall": (_frac(sum(s == "CLOSED" for _, s in gold_closed), len(gold_closed))
                          if gold_closed else "n/a: no gold CLOSED rows in the dev set"),
        "coverage": _frac(len(decided), len(scored)),
        "accuracy_on_decided": _frac(len(correct), len(decided)),
    }


def undetermined_reasons(runs: Sequence[RunRecord]) -> list[tuple[str, int, list[str]]]:
    """Why E5 said UNDETERMINED: each reason code of each UNDETERMINED condition, counted per
    condition, with the runs it occurs in. A run with no UNDETERMINED condition (coverage,
    no conditions) contributes its gap-level reason codes once."""
    counts: Counter[str] = Counter()
    where: dict[str, list[str]] = {}
    for r in runs:
        if r.status != "UNDETERMINED":
            continue
        label = f"{r.target.row_id} {r.target.kind} {r.target.as_of}"
        conds = [c for c in r.details.get("conditions", []) if c.get("state") == "UNDETERMINED"]
        groups = [c.get("reason_codes", []) for c in conds] if conds else [r.reason_codes]
        for codes in groups:
            for code in dict.fromkeys(codes):
                counts[code] += 1
                if label not in where.setdefault(code, []):
                    where[code].append(label)
    return [(code, n, where[code]) for code, n in sorted(counts.items(),
                                                         key=lambda kv: (-kv[1], kv[0]))]


def e5_extra_metrics(runs: Sequence[RunRecord]) -> dict[str, str]:
    after = [r for r in runs if r.recall20 is not None]
    attributed = [r for r in runs if r.attribution is not None]
    ok = sum(r.quotes[0] for r in runs)
    total = sum(r.quotes[1] for r in runs)
    return {"closing_paper_recall@20": _frac(sum(bool(r.recall20) for r in after), len(after)),
            "evidence_attribution": _frac(sum(bool(r.attribution) for r in attributed),
                                          len(attributed)),
            "quote_verification": _frac(ok, total)}


def ablation_status(details: dict[str, Any], t: E5Thresholds, **flags: bool) -> str | None:
    """B5: recompute the gap status from the stored features with one gate switched off."""
    from engines.e5_verify.rules import (
        CoverageRecord,
        EvidenceFeatures,
        condition_state,
        coverage_adequacy,
        gap_status,
    )

    if details.get("incomplete"):
        return None
    if details.get("invalid_at_source"):
        return "UNDETERMINED"
    cov = details.get("coverage", {})
    record = CoverageRecord(cov.get("full_text_papers", 0),
                            cov.get("passages_per_condition", {}),
                            cov.get("sources_used", 0), cov.get("affecting_skips", []))
    verdict = coverage_adequacy(record, t)
    states = []
    for c in details.get("conditions", []):
        feats = [EvidenceFeatures(**{**f, "available_date": None}) for f in c["features"]]
        failed = "extraction_failed" in c["reason_codes"]
        states.append(condition_state(c["condition_id"], feats, verdict, t,
                                      extraction_failed=failed, **flags).state)
    return gap_status(states, conditions_formed=bool(details.get("conditions"))).status
