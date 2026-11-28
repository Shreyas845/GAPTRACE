"""Phase 4A orchestration for one gap at a time (Parts A2, B and C1).

Input is a `GapRowInput`: the source paper, the gap quote and the source year of a dev row,
nothing else (Addendum 4 D1). The gap is formed from the quote, its conditions are drafted,
reviewed and frozen, everything is stored (closure_conditions is append-only), and only then
can a closure pool be built for it. No gap status is assigned here.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from contracts import ClosureCondition, EvidenceRecord, GapObject, PaperRecord
from core.db import repository
from core.db.models import (
    ConditionSetRow,
    PaperRecordRow,
    SnapshotPaperRow,
    SnapshotRow,
)
from core.llm import LLMClient
from engines.common import EngineContext
from engines.e2_corpus.date_store import load_available_dates, resolve_dates
from engines.e2_corpus.paper_text import DbPaperText, stored_paper
from engines.e5_verify.conditions import (
    RULE_VERSION,
    ConditionSet,
    form_conditions,
    qualifier_coverage,
)
from engines.e5_verify.formation import QuoteGap, gap_from_quote
from eval.gold_loaders import GapRowInput, PaperRef


@dataclass
class PreparedGap:
    row_id: str
    snapshot_id: str
    source: PaperRecord
    t0: date
    t0_source: str
    quote_gap: QuoteGap
    conditions: ConditionSet | None = None
    stored_frozen: list[ClosureCondition] = field(default_factory=list)
    source_text: str = ""
    previous_frozen: list[ClosureCondition] = field(default_factory=list)

    @property
    def gap(self) -> GapObject:
        return self.quote_gap.gap


def find_source(engine: Engine, ref: PaperRef,
                snapshot_id: str | None = None) -> tuple[str, PaperRecord] | None:
    """(snapshot_id, record) of the newest snapshot that contains the paper."""
    cond = (or_(PaperRecordRow.arxiv_id == ref.value,
                PaperRecordRow.doi == f"10.48550/arxiv.{ref.value.lower()}")
            if ref.kind == "arxiv" else PaperRecordRow.doi == ref.value)
    with Session(engine) as session:
        query = (select(SnapshotPaperRow.snapshot_id, PaperRecordRow.paper_id)
                 .join(PaperRecordRow, PaperRecordRow.paper_id == SnapshotPaperRow.paper_id)
                 .join(SnapshotRow, SnapshotRow.snapshot_id == SnapshotPaperRow.snapshot_id)
                 .where(cond).order_by(SnapshotRow.created_at.desc()))
        if snapshot_id:
            query = query.where(SnapshotPaperRow.snapshot_id == snapshot_id)
        hit = session.execute(query.limit(1)).first()
        if hit is None:
            if snapshot_id:
                return None
            record = stored_paper(engine, ref.kind, ref.value)
            return ("direct", record) if record is not None else None
        record = repository.load_in(session, PaperRecord, "paper_id", [hit[1]])[0]
    return hit[0], record


def prepare_gap(ctx: EngineContext, engine: Engine, texts: DbPaperText,
                row: GapRowInput, source: PaperRecord, *, arxiv: Any, today: date,
                label: str = "direct") -> PreparedGap:
    """Part A2: the gap from the row's quote, with t0 = the source's available_date."""
    dates = load_available_dates(engine, [source.paper_id])
    if source.paper_id not in dates:
        resolve_dates(engine, [source.paper_id], arxiv, today=today, run_id=ctx.run_id)
        dates = load_available_dates(engine, [source.paper_id])
    available, _ = dates.get(source.paper_id, (None, False))
    if available is not None:
        t0, t0_source = available, "available_date"
    else:
        t0, t0_source = date(row.source_year, 1, 1), "source_year"
    chunks = texts.paper_chunks(source.paper_id)
    quote_gap = gap_from_quote(ctx, source, chunks, texts.canonical_text, row.gap_quote,
                               t0=t0, origin=f"dev row {row.row_id}")
    return PreparedGap(row.row_id, label, source, t0, t0_source, quote_gap,
                       source_text=texts.full_text(source.paper_id))


def latest_condition_set(engine: Engine, gap_id: str) -> ConditionSetRow | None:
    with Session(engine) as session:
        return session.scalars(select(ConditionSetRow).where(ConditionSetRow.gap_id == gap_id)
                               .order_by(ConditionSetRow.created_at.desc()).limit(1)).first()


def stored_frozen_conditions(engine: Engine, gap_id: str) -> list[ClosureCondition]:
    """The conditions of a gap's newest condition set, if that set froze any."""
    latest = latest_condition_set(engine, gap_id)
    if latest is None or latest.outcome != "frozen":
        return []
    with Session(engine) as session:
        found = repository.load_in(session, ClosureCondition, "condition_id",
                                   list(latest.condition_ids))
    order = {cid: i for i, cid in enumerate(latest.condition_ids)}
    return sorted(found, key=lambda c: order[c.condition_id])


def freeze_conditions(ctx: EngineContext, engine: Engine, prepared: PreparedGap,
                      llm: LLMClient, *, grounded: bool = True) -> PreparedGap:
    """Part B: draft, review and freeze; store the gap, its evidence and every condition
    (FROZEN and REJECTED) before anything can retrieve closure candidates (D4)."""
    gap = prepared.gap
    prepared.previous_frozen = stored_frozen_conditions(engine, gap.gap_id)
    version = max((c.version for c in prepared.previous_frozen), default=0) + 1
    prepared.conditions = form_conditions(
        ctx, gap, prepared.quote_gap.evidence.quote if prepared.quote_gap.evidence
        else gap.statement, prepared.source.title, llm, now=ctx.clock(),
        source_text=prepared.source_text if grounded else None, version=version)
    records: list[Any] = [gap, *prepared.conditions.records]
    if prepared.quote_gap.evidence is not None:
        records.insert(0, prepared.quote_gap.evidence)
    cs = prepared.conditions
    ids = [c.condition_id for c in cs.frozen]
    set_key = json.dumps([gap.gap_id, ids, cs.outcome, RULE_VERSION, ctx.run_id])
    with Session(engine) as session, session.begin():
        folded = prepared.quote_gap.case_folded
        repository.insert_many(session, records, row_extras=lambda r: (
            {"case_folded": folded} if isinstance(r, EvidenceRecord) else {}))
        session.execute(pg_insert(ConditionSetRow).values(
            set_id="CS-" + hashlib.sha256(set_key.encode("utf-8")).hexdigest()[:16],
            gap_id=gap.gap_id, condition_ids=ids, content_hash=cs.content_hash,
            outcome=cs.outcome, rule_version=RULE_VERSION, generator=cs.generator,
            critic=cs.critic, attempts=cs.attempts, frozen_at=cs.frozen_at,
            created_at=ctx.clock(), run_id=ctx.run_id, is_mock=ctx.is_mock
        ).on_conflict_do_nothing())
    prepared.stored_frozen = stored_frozen_conditions(engine, gap.gap_id)
    return prepared


def review_markdown(items: Sequence[PreparedGap]) -> str:
    """Part B2: one section per gap for human review of the conditions."""
    out = ["# Closure conditions for review", "",
           "Conditions are drafted by an LLM, rejected or validated by deterministic rules "
           "(Addendum 4 D5), then frozen. Critic notes are advisory. No gap status is "
           "assigned in Phase 4A.", ""]
    for p in items:
        gap, cs = p.gap, p.conditions
        out += [f"## {p.row_id}: gap {gap.gap_id}", "",
                f"- Source: {p.source.title} ({p.source.paper_id}), snapshot {p.snapshot_id}",
                f"- t0: {gap.t0} (from {p.t0_source})",
                f"- Quote located in canonical text: "
                f"{'yes' if p.quote_gap.evidence else 'no'}; eligible: {gap.eligible} "
                f"({gap.eligibility_reason})", "", "> " + " ".join(gap.statement.split()), ""]
        if cs is None:
            out += ["Conditions not formed (not run).", ""]
            continue
        out += [f"Outcome: **{cs.outcome}** after {cs.attempts} attempt(s); generator "
                f"{cs.generator}; critic {cs.critic}; content hash {cs.content_hash[:16]}", ""]
        out += ["| attempt | # | state | condition | checks | critic |",
                "|---|---|---|---|---|---|"]
        for r in cs.reviews:
            critic = ("" if r.critic is None else
                      f"checkable={r.critic.checkable}, keeps_qualifiers="
                      f"{r.critic.keeps_qualifiers}: {r.critic.note}")
            out.append(f"| {r.attempt} | {r.index} | {r.state} | {r.draft.text} | "
                       f"{'; '.join(r.reasons) or 'passed'} | {critic} |")
        out.append("")
        for c in p.stored_frozen:  # as stored: an identical earlier freeze keeps its time
            out.append(f"- FROZEN `{c.condition_id}` v{c.version} at "
                       f"{c.frozen_at:%Y-%m-%d %H:%M:%S %Z}: {c.text}")
        covered, missing = qualifier_coverage(gap.statement, [c.text for c in p.stored_frozen])
        out += ["", f"Qualifier coverage (advisory): kept {covered or '-'}; missing "
                    f"{missing or '-'}"]
        if cs.failures:
            out += ["", "LLM failures: " + "; ".join(cs.failures)]
        out.append("")
    return "\n".join(out)


def write_review(run_dir: Path, items: Sequence[PreparedGap],
                 summary: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "conditions_review.md").write_text(review_markdown(items), encoding="utf-8")
    payload = [{"row_id": p.row_id, "gap": p.gap.model_dump(mode="json"),
                "outcome": p.conditions.outcome if p.conditions else None,
                "frozen": [c.model_dump(mode="json") for c in p.stored_frozen],
                "rejected": [c.model_dump(mode="json") for c in
                             (p.conditions.rejected if p.conditions else [])]}
               for p in items]
    (run_dir / "conditions.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str),
                                          encoding="utf-8")
