"""verify-gap: E5 for one dev gap at one as_of (Addendum 5 V2-V10).

The gap (from its row's quote) and its current frozen conditions come from Phase 4A; the
closure pool is found or built at the as_of (D6); passages come from the pool's papers
available at the as_of; E5 assesses and the rules decide; everything is stored
append-only. Only coverage-blocked UNDETERMINED gaps are retried with a widened pool, at
most twice (V8). Nothing here reads gold answers (D1).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from sqlalchemy import Engine, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from adapters.nli import NLIModel
from adapters.reranker import Reranker
from contracts import ClosureCondition, EvidenceRecord, GapObject, PaperRecord
from core.config import DepthProfile
from core.db import repository
from core.db.models import GapPoolRow, VerdictDetailRow
from core.llm import CallBudgetExhausted, LLMClient, NoProviderAvailable
from core.provenance import utc_now
from engines.common import EngineContext
from engines.e2_corpus.build import BuildServices
from engines.e2_corpus.paper_text import DbPaperText
from engines.e2_corpus.pool import (
    PoolPassages,
    PoolRequest,
    build_gap_pool,
    pool_passages,
)
from engines.e5_verify.rules import (
    RULES_VERSION,
    CoverageRecord,
    only_coverage_blocked,
    thresholds_hash,
)
from engines.e5_verify.verify import (
    GapAssessment,
    Passage,
    assess_gap,
    unassessable,
    verdict_records,
)
from orchestration.gap_rows import PreparedGap, latest_condition_set, stored_frozen_conditions

WIDEN_STEP = 15
MAX_EXTRA_ROUNDS = 2


@dataclass
class VerifyOutcome:
    row_id: str
    gap_id: str
    as_of: date
    status: str | None
    incomplete: str | None
    detail_id: str
    pool_id: str | None
    assessment: GapAssessment
    details: dict[str, Any]


def find_pool(engine: Engine, gap_id: str, condition_ids: list[str], as_of: date,
              profile: str) -> str | None:
    """A stored pool of this gap and frozen set that serves `as_of` (its as_of_max is on or
    after it): one pool per gap at the latest as_of needed (D6)."""
    with Session(engine) as session:
        rows = session.scalars(select(GapPoolRow).where(
            GapPoolRow.gap_id == gap_id, GapPoolRow.profile == profile,
            GapPoolRow.as_of_max >= as_of).order_by(GapPoolRow.as_of_max.desc(),
                                                    GapPoolRow.created_at.desc())).all()
    for row in rows:
        if sorted(row.condition_ids) == sorted(condition_ids) \
                and (row.coverage or {}).get("cap") in (None, _default_cap(profile)):
            return row.pool_id
    return None


def _default_cap(profile: str) -> int:
    from core.config import PROFILES
    return PROFILES[profile].pool_size


def ensure_pool(svc: BuildServices, reranker: Reranker, prepared: PreparedGap,
                frozen: list[ClosureCondition], as_of: date, size: int | None = None) -> str:
    return ensure_gap_pool(svc, reranker, prepared.gap, prepared.source, prepared.t0, frozen,
                           as_of, size)


def ensure_gap_pool(svc: BuildServices, reranker: Reranker, gap: GapObject, source: PaperRecord,
                    t0: date, frozen: Sequence[ClosureCondition], as_of: date,
                    size: int | None = None) -> str:
    """The stored pool of this gap and frozen set that serves `as_of`, else a new one (D6).
    verify-gap and the workflow both come here, so an idea run reuses cached pools."""
    if size is None:
        found = find_pool(svc.engine, gap.gap_id, [c.condition_id for c in frozen], as_of,
                          svc.profile.name)
        if found:
            return found
    return build_gap_pool(svc, reranker, PoolRequest(gap, list(frozen), source, t0, as_of,
                                                     size)).pool_id


@dataclass
class PoolAssessment:
    assessment: GapAssessment
    pool_id: str
    rounds: int
    coverage_counts: dict[str, Any]
    excluded: list[str]


def pool_assess(svc: BuildServices, reranker: Reranker, nli: NLIModel, llm: LLMClient,
                ctx: EngineContext, gap: GapObject, source: PaperRecord, t0: date,
                frozen: Sequence[ClosureCondition], text_of: Any, *,
                query_instruction: str = "") -> PoolAssessment:
    """E5 on the gap's closure pool at ctx.as_of, widened at most twice when only coverage
    blocks a decision (V8)."""
    profile: DepthProfile = svc.profile
    size: int | None = None
    rounds = 0
    while True:
        pool_id = ensure_gap_pool(svc, reranker, gap, source, t0, frozen, ctx.as_of, size)
        pp = pool_passages(svc.engine, svc.embedder, reranker, pool_id, ctx.as_of, frozen,
                           source, profile.passages_per_condition,
                           search=svc.settings.pool_search,
                           query_instruction=query_instruction, run_id=ctx.run_id,
                           is_mock=ctx.is_mock)
        coverage = CoverageRecord(
            full_text_papers=pp.full_text_papers,
            passages_per_condition={c: len(v) for c, v in pp.by_condition.items()},
            sources_used=pp.sources_used, affecting_skips=pp.affecting_skips)
        counts = {"full_text_papers": pp.full_text_papers,
                  "papers_at_as_of": pp.papers_at_as_of,
                  "passages_per_condition": coverage.passages_per_condition,
                  "sources_used": pp.sources_used, "affecting_skips": pp.affecting_skips}
        assessment = assess_gap(
            ctx, gap, frozen, _passages(pp), coverage, source.title, text_of, llm, nli,
            profile.e5, samples=3 if profile.name == "full" else 1,
            second_opinion_for_all=profile.name == "full")
        blocked = assessment.gap_result is not None and only_coverage_blocked(
            [(c.state, c.reason_codes) for c in assessment.conditions])
        if assessment.incomplete or not blocked or rounds >= MAX_EXTRA_ROUNDS:
            return PoolAssessment(assessment, pool_id, rounds, counts,
                                  pp.excluded_source_versions)
        rounds += 1
        size = profile.pool_size + WIDEN_STEP * rounds


class PoolBuildFailed(RuntimeError):
    """A gap pool could not be built (network, provider or date window): the gap is
    reported incomplete, never given a verdict (V10)."""


@dataclass
class GraphPools:
    """Gap pools for the workflow graph (Addendum 6 0.5): the same find-or-build and
    widening as verify-gap, so a run reuses the pools verify-gap or prebuild-pools cached."""
    svc: BuildServices
    reranker: Reranker
    query_instruction: str = ""
    offline: bool = False  # B5: stored pools only; a missing pool leaves the gap incomplete

    def papers(self, paper_ids: Iterable[str]) -> dict[str, PaperRecord]:
        with Session(self.svc.engine) as session:
            return {p.paper_id: p for p in repository.load_in(session, PaperRecord, "paper_id",
                                                               paper_ids)}

    def _require_stored(self, gap: GapObject, frozen: Sequence[ClosureCondition],
                        as_of: date) -> None:
        if self.offline and find_pool(self.svc.engine, gap.gap_id,
                                      [c.condition_id for c in frozen], as_of,
                                      self.svc.profile.name) is None:
            raise PoolBuildFailed("offline mode: no stored pool for this gap; run "
                                  "prebuild-pools first")

    def source_t0(self, gap: GapObject, source: PaperRecord) -> date:
        """The pool window starts after t0: the gap's own t0 (the source's available_date),
        else the source's first version or publication date."""
        t0 = gap.t0 or source.first_version_date or source.published_date
        if t0 is None:
            raise PoolBuildFailed(f"no date for source {source.paper_id}: pool window unknown")
        return t0

    def pool_id(self, ctx: EngineContext, gap: GapObject, source: PaperRecord,
                frozen: Sequence[ClosureCondition]) -> str:
        t0 = self.source_t0(gap, source)
        self._require_stored(gap, frozen, ctx.as_of)
        try:
            return ensure_gap_pool(replace(self.svc, run_id=ctx.run_id), self.reranker, gap,
                                   source, t0, frozen, ctx.as_of)
        except Exception as exc:  # noqa: BLE001 - any build failure leaves the gap incomplete
            raise PoolBuildFailed(f"{type(exc).__name__}: {exc}"[:300]) from exc

    def assess(self, ctx: EngineContext, gap: GapObject, source: PaperRecord,
               frozen: Sequence[ClosureCondition], llm: LLMClient,
               nli: NLIModel) -> PoolAssessment:
        svc = replace(self.svc, run_id=ctx.run_id)
        t0 = self.source_t0(gap, source)
        self._require_stored(gap, frozen, ctx.as_of)
        try:
            return pool_assess(svc, self.reranker, nli, llm, ctx, gap, source, t0, frozen,
                               DbPaperText(svc.engine).canonical_text,
                               query_instruction=self.query_instruction)
        except (CallBudgetExhausted, NoProviderAvailable):
            raise
        except Exception as exc:  # noqa: BLE001 - pool build or passage failure
            raise PoolBuildFailed(f"{type(exc).__name__}: {exc}"[:300]) from exc


def _passages(pp: PoolPassages) -> dict[str, list[Passage]]:
    return {cid: [Passage(p.chunk, p.paper, p.rerank, p.abstract_only, p.available_date,
                          p.cites_source) for p in ps] for cid, ps in pp.by_condition.items()}


def verify_prepared(svc: BuildServices, reranker: Reranker, nli: NLIModel, llm: LLMClient,
                    prepared: PreparedGap, as_of: date, *, run_id: str,
                    query_instruction: str = "", is_mock: bool = False) -> VerifyOutcome:
    profile: DepthProfile = svc.profile
    texts = DbPaperText(svc.engine)
    ctx = EngineContext(run_id=run_id, as_of=as_of, is_mock=is_mock, profile=profile,
                        corpus_snapshot_id=prepared.snapshot_id)
    frozen = stored_frozen_conditions(svc.engine, prepared.gap.gap_id)
    condition_set = latest_condition_set(svc.engine, prepared.gap.gap_id)
    pool_id: str | None = None
    rounds = 0
    coverage_counts: dict[str, Any] = {}
    excluded: list[str] = []
    if prepared.quote_gap.evidence is None:
        assessment = unassessable(prepared.gap, as_of, invalid_at_source=True,
                                  conditions_formed=bool(frozen))
    elif not frozen:
        assessment = unassessable(prepared.gap, as_of, invalid_at_source=False,
                                  conditions_formed=False)
    else:
        pa = pool_assess(svc, reranker, nli, llm, ctx, prepared.gap, prepared.source,
                         prepared.t0, frozen, texts.canonical_text,
                         query_instruction=query_instruction)
        assessment, pool_id, rounds = pa.assessment, pa.pool_id, pa.rounds
        coverage_counts, excluded = pa.coverage_counts, pa.excluded
    details = _details(prepared, as_of, assessment, frozen, condition_set, pool_id, rounds,
                       coverage_counts, excluded, profile, llm, nli, reranker, svc)
    detail_id = "VD-" + hashlib.sha256(json.dumps(
        [prepared.gap.gap_id, as_of.isoformat(), run_id]).encode()).hexdigest()[:16]
    assessments, verdict = verdict_records(ctx, assessment, search_rounds=rounds, notes={
        "detail_id": detail_id, "pool_id": pool_id, "t0": prepared.t0,
        "coverage_adequate": assessment.coverage.adequate if assessment.coverage else None})
    with Session(svc.engine) as session, session.begin():
        evidence: list[EvidenceRecord] = list({e.evidence_id: e for e in
                                               assessment.evidence}.values())
        repository.insert_many(session, [*evidence, *assessments,
                                         *([verdict] if verdict else [])])
        session.execute(pg_insert(VerdictDetailRow).values(
            detail_id=detail_id, gap_id=prepared.gap.gap_id, as_of=as_of,
            status=verdict.status if verdict else None,
            incomplete=assessment.incomplete is not None, pool_id=pool_id,
            profile=profile.name, details=json.loads(json.dumps(details, default=str)),
            created_at=utc_now(), run_id=run_id, is_mock=is_mock).on_conflict_do_nothing())
    return VerifyOutcome(prepared.row_id, prepared.gap.gap_id, as_of,
                         verdict.status if verdict else None, assessment.incomplete,
                         detail_id, pool_id, assessment, details)


def _details(prepared: PreparedGap, as_of: date, a: GapAssessment,
             frozen: list[ClosureCondition], condition_set: Any, pool_id: str | None,
             rounds: int, coverage_counts: dict[str, Any], excluded: list[str],
             profile: DepthProfile, llm: LLMClient, nli: NLIModel, reranker: Reranker,
             svc: BuildServices) -> dict[str, Any]:
    from engines.e2_corpus.pool import _stored

    evidence = {e.evidence_id: e for e in a.evidence}
    pool = _stored(svc.engine, pool_id) if pool_id else None
    conditions = []
    for c in a.conditions:
        cond = next(x for x in frozen if x.condition_id == c.condition_id)
        conditions.append({
            "condition_id": c.condition_id, "text": cond.text, "version": cond.version,
            "state": c.state, "adequacy": c.adequacy, "evidence_strength": c.evidence_strength,
            "reason_codes": c.reason_codes,
            "support": [{"evidence_id": e.evidence_id, "paper_id": e.paper_id,
                         "chunk_id": e.chunk_id, "quote": e.quote, "char_start": e.char_start,
                         "char_end": e.char_end, "quote_verified": e.quote_verified,
                         "abstract_only": e.abstract_only, "rationale": e.rationale}
                        for i in c.support_ids if (e := evidence.get(i))],
            "contradicting": c.contradicting,
            "features": [f.__dict__ for f in a.features.get(c.condition_id, [])]})
    return {
        "row_id": prepared.row_id, "gap_id": prepared.gap.gap_id,
        "gap_statement": prepared.gap.statement, "as_of": as_of, "t0": prepared.t0,
        "t0_source": prepared.t0_source, "source_paper_id": prepared.source.paper_id,
        "source_title": prepared.source.title,
        "status": a.gap_result.status if a.gap_result else None,
        "invalid_at_source": a.gap_result.invalid_at_source if a.gap_result else None,
        "gap_reason_codes": a.gap_result.reason_codes if a.gap_result else [],
        "incomplete": a.incomplete, "failures": a.failures,
        "rules_version": RULES_VERSION, "thresholds_hash": thresholds_hash(profile.e5),
        "thresholds": profile.e5.model_dump(), "profile": profile.name,
        "model_ids": {"llm": a.models, "nli": nli.model_id,
                      "reranker": getattr(reranker, "model_id", None),
                      "embedder": svc.embedder.model_id},
        "prompt_versions": {**_prompt_versions(llm),
                            **(condition_set and {"conditions_set": condition_set.set_id}
                               or {})},
        "condition_set": condition_set.set_id if condition_set else None,
        "pool_id": pool_id, "pool_coverage": pool.coverage if pool else None,
        "pool_search": svc.settings.pool_search,
        "coverage": {**coverage_counts,
                     "adequate": a.coverage.adequate if a.coverage else None,
                     "reasons": a.coverage.reasons if a.coverage else []},
        "search_rounds": rounds, "excluded_source_versions": excluded,
        "second_opinions": a.second_opinions, "conditions": conditions}


def _prompt_versions(llm: LLMClient) -> dict[str, str]:
    out: dict[str, str] = {}
    for u in llm.usage.records:
        if u.get("prompt_name"):
            out[u["prompt_name"]] = f"{u.get('prompt_version')}+{str(u.get('prompt_sha256'))[:12]}"
    return out


def expected_e5_calls(n_conditions: int, k: int, profile: DepthProfile) -> dict[str, int]:
    """Upper bounds printed before a real run (V10): per condition one extraction call per
    sample and at most one second opinion per passage."""
    samples = 3 if profile.name == "full" else 1
    return {"llm_extraction": n_conditions * samples * (1 + MAX_EXTRA_ROUNDS),
            "llm_second_opinion_max": n_conditions * k * (1 + MAX_EXTRA_ROUNDS)}


def format_verdict(d: dict[str, Any]) -> str:
    """One verdict as readable text (A2)."""
    lines = [f"Verdict for {d.get('row_id')} gap {d['gap_id']} as of {d['as_of']}: "
             f"{d.get('status') or 'INCOMPLETE'}"
             + (" (invalid at source)" if d.get("invalid_at_source") else ""),
             f"  gap: {' '.join(str(d.get('gap_statement')).split())}",
             f"  source: {d.get('source_title')} ({d.get('source_paper_id')}); t0 {d.get('t0')} "
             f"from {d.get('t0_source')}",
             f"  reasons: {d.get('gap_reason_codes')}; rules {d.get('rules_version')}; "
             f"thresholds {str(d.get('thresholds_hash'))[:12]}; profile {d.get('profile')}",
             f"  pool {d.get('pool_id')}; search rounds {d.get('search_rounds')}; coverage "
             f"adequate {d['coverage'].get('adequate')} {d['coverage'].get('reasons') or ''}",
             f"  models {d.get('model_ids')}", f"  prompts {d.get('prompt_versions')}"]
    if d.get("incomplete"):
        lines.append(f"  INCOMPLETE: {d['incomplete']} (excluded from metrics)")
    for c in d.get("conditions", []):
        lines.append(f"  condition {c['condition_id']} v{c['version']}: {c['state']} "
                     f"({c['adequacy']}, {c['evidence_strength']}) {c['reason_codes']}")
        lines.append(f"    text: {c['text']}")
        for e in c["support"]:
            lines.append(f"    evidence {e['evidence_id']} paper {e['paper_id']} chunk "
                         f"{e['chunk_id']} [{e['char_start']}:{e['char_end']}] verified "
                         f"{e['quote_verified']} abstract_only {e['abstract_only']}")
            lines.append(f"      \"{' '.join(e['quote'].split())}\"")
        for x in c["contradicting"]:
            lines.append(f"    contradicting ({x['stance']}): chunk {x['chunk_id']} paper "
                         f"{x['paper_id']} contradiction {x['contradiction']}")
    return "\n".join(lines)


def load_details(engine: Engine, gap_id: str, as_of: date | None = None) -> list[dict[str, Any]]:
    with Session(engine) as session:
        query = select(VerdictDetailRow).where(VerdictDetailRow.gap_id == gap_id)
        if as_of is not None:
            query = query.where(VerdictDetailRow.as_of == as_of)
        rows = session.scalars(query.order_by(VerdictDetailRow.created_at)).all()
        return [dict(r.details) for r in rows]
