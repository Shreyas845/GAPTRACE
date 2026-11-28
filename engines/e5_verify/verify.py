"""E5 verification of one gap at one as_of (Addendum 5 V2-V6, V9, V10).

Features only come from models: NLI scores, the batched E4 closure extraction (1 sample on
fast, 3 with a majority vote on full), a deterministic scope match, and a second opinion
from a different provider (fast: only where the evidence would give MET or PARTLY_MET).
States and statuses come only from `rules`. A run that hits the call budget or exhausts
every provider stops and is marked incomplete; it has no verdict (V10).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel

from adapters.nli import NLIModel
from contracts import (
    ClosureCondition,
    ConditionAssessment,
    EvidenceRecord,
    GapObject,
    GapVerdict,
    PaperRecord,
)
from core.config.e5 import E5Thresholds
from core.llm import CallBudgetExhausted, LLMClient, LLMValidationError, NoProviderAvailable
from core.llm.prompts import load_prompt
from core.provenance import assessment_id
from engines.common import EngineContext
from engines.e4_evidence.roles import ClosurePassage, extract_closure_batch
from engines.e5_verify.conditions import condition_qualifiers
from engines.e5_verify.rules import (
    RULES_VERSION,
    ConditionResult,
    CoverageRecord,
    CoverageVerdict,
    EvidenceFeatures,
    GapResult,
    condition_state,
    coverage_adequacy,
    gap_status,
    is_caption,
    majority,
    needs_second_opinion,
)

ENGINE = "e5_verify"
VERSION = "0.6.0"
SECOND_OPINION_PROMPT = ("e5_second_opinion", "v1")


class SecondOpinion(BaseModel):
    verdict: Literal["full", "partial", "none"]
    reason: str


@dataclass(frozen=True)
class Passage:
    chunk: Any  # contracts.Chunk
    paper: PaperRecord
    rerank: float
    abstract_only: bool
    available_date: date | None
    cites_source: bool


@dataclass
class GapAssessment:
    gap: GapObject
    as_of: date
    gap_result: GapResult | None
    conditions: list[ConditionResult] = field(default_factory=list)
    features: dict[str, list[EvidenceFeatures]] = field(default_factory=dict)
    evidence: list[EvidenceRecord] = field(default_factory=list)
    second_opinions: list[dict[str, Any]] = field(default_factory=list)
    coverage: CoverageVerdict | None = None
    incomplete: str | None = None
    models: dict[str, list[str]] = field(default_factory=dict)
    prompt_versions: dict[str, str] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


def scope_match(condition_text: str, passage_text: str) -> bool:
    """Deterministic: every qualifier of the condition (numbers with units, model sizes,
    dataset and model names) appears in the passage; true when the condition has none."""
    haystack = passage_text.lower()
    return all(q in haystack for q in condition_qualifiers(condition_text))


_BOUNDARY = re.compile(r"[.!?](?=\s)|\n\s*\n")
PREMISE_MAX_CHARS = 600


def quote_premise(text: str, start: int, end: int, max_chars: int = PREMISE_MAX_CHARS) -> str:
    """Addendum 6 0.2: the NLI premise is the verified quote widened to its enclosing
    sentence(s) inside the passage, at most `max_chars` (the quote itself is always kept)."""
    start = max(0, min(start, len(text)))
    end = max(start, min(end, len(text)))
    left = 0
    for m in _BOUNDARY.finditer(text, 0, start):
        left = m.end()
    while left < start and text[left].isspace():
        left += 1
    if end > start and text[end - 1] in ".!?":
        right = end
    else:
        nxt = _BOUNDARY.search(text, end)
        if nxt is None:
            right = len(text)
        else:
            right = nxt.start() + 1 if text[nxt.start()] in ".!?" else nxt.start()
    if right - left > max_chars:
        budget = max(0, max_chars - (end - start))
        extra_left = min(start - left, budget // 2)
        extra_right = min(right - end, budget - extra_left)
        left, right = start - extra_left, end + extra_right
    return text[left:right].strip()


def _premise(p: Passage, record: EvidenceRecord | None) -> tuple[str, str]:
    """(premise, kind): the quote in its sentence for a verified extraction inside this
    chunk, else the whole chunk (unextracted passages keep chunk NLI for contradictions)."""
    if record is None or not record.quote_verified:
        return p.chunk.text, "chunk"
    rel_start = record.char_start - p.chunk.char_start
    rel_end = record.char_end - p.chunk.char_start
    if 0 <= rel_start <= rel_end <= len(p.chunk.text) \
            and p.chunk.text[rel_start:rel_end] == record.quote:
        return quote_premise(p.chunk.text, rel_start, rel_end), "quote"
    return record.quote, "quote"


def _ask_second_opinion(llm: LLMClient, condition: ClosureCondition, source_title: str,
                        passage: Passage, quote: str, exclude: str | None) -> tuple[str, str]:
    prompt = load_prompt(*SECOND_OPINION_PROMPT)
    content = prompt.render(condition_text=condition.text, source_title=source_title,
                            paper_title=passage.paper.title, quote=quote,
                            passage=passage.chunk.text)
    result = llm.structured([{"role": "user", "content": content}], SecondOpinion,
                            schema_version="e5-second-opinion-v1", temperature=0.0,
                            role="second_opinion", sensitivity="public",
                            exclude=[exclude] if exclude else [], prompt=prompt)
    return result.value.verdict, f"{result.provider}/{result.model}"


def assess_gap(ctx: EngineContext, gap: GapObject, conditions: Sequence[ClosureCondition],
               passages: Mapping[str, Sequence[Passage]], coverage: CoverageRecord,
               source_title: str, text_of: Callable[[str], str | None], llm: LLMClient,
               nli: NLIModel, t: E5Thresholds, *, samples: int = 1,
               second_opinion_for_all: bool = False) -> GapAssessment:
    out = GapAssessment(gap=gap, as_of=ctx.as_of, gap_result=None)
    out.coverage = coverage_adequacy(coverage, t)
    extraction_models: list[str] = []
    opinion_models: list[str] = []
    try:
        for cond in conditions:
            ps = list(passages.get(cond.condition_id, []))
            batches = [extract_closure_batch(
                ctx, [ClosurePassage(p.chunk, p.paper, p.abstract_only) for p in ps],
                cond.condition_id, cond.text, source_title, text_of, llm,
                sample_index=s, temperature=0.0 if samples == 1 else 0.5)
                for s in range(samples)] if ps else []
            failed = next((b.failed for b in batches if b.failed), None)
            if failed:
                out.failures.append(f"{cond.condition_id}: {failed}")
            provider = next((b.provider for b in batches if b.provider), None)
            extraction_models += [f"{b.provider}/{b.model}" for b in batches if b.provider]
            chosen = []
            for i, _p in enumerate(ps):
                strengths = [b.findings[i].item.strength if i in b.findings else None
                             for b in batches]
                strength, agree = majority(strengths) if samples > 1 else (
                    strengths[0] if strengths else None, True)
                finding = next((b.findings[i] for b in batches if i in b.findings
                                and b.findings[i].item.strength == strength), None)
                chosen.append((strength, agree, finding))
            premises = [_premise(p, f.evidence if f else None)
                        for p, (_s, _a, f) in zip(ps, chosen, strict=True)]
            scores = nli.predict([(premise, cond.text) for premise, _k in premises])
            features: list[EvidenceFeatures] = []
            for i, p in enumerate(ps):
                strength, agree, finding = chosen[i]
                record = finding.evidence if finding else None
                if record is not None:
                    out.evidence.append(record)
                s = scores[i]
                premise, premise_kind = premises[i]
                features.append(EvidenceFeatures(
                    chunk_id=p.chunk.chunk_id, paper_id=p.paper.paper_id,
                    evidence_id=record.evidence_id if record else None,
                    entailment=s.entailment, contradiction=s.contradiction,
                    neutral=s.neutral, strength=strength if record else None,
                    quote_verified=bool(record and record.quote_verified),
                    describes_source=bool(finding and finding.item.describes_source_paper),
                    scope_match=scope_match(cond.text, p.chunk.text),
                    abstract_only=p.abstract_only, rerank=p.rerank,
                    available_date=p.available_date, cites_source=p.cites_source,
                    second_opinion=None, samples_agree=agree,
                    caption=bool(record and (is_caption(record.quote) or is_caption(premise))),
                    premise=premise_kind))
            for j, f in enumerate(features):
                ask = (f.strength is not None and f.quote_verified) if second_opinion_for_all \
                    else needs_second_opinion(f, t)
                if not ask:
                    continue
                quote = next(e.quote for e in out.evidence if e.evidence_id == f.evidence_id)
                verdict, model = _ask_second_opinion(llm, cond, source_title, ps[j], quote,
                                                     provider)
                opinion_models.append(model)
                out.second_opinions.append({"condition_id": cond.condition_id,
                                            "chunk_id": f.chunk_id, "verdict": verdict,
                                            "model": model})
                features[j] = EvidenceFeatures(**{**f.__dict__, "second_opinion": verdict})
            out.features[cond.condition_id] = features
            out.conditions.append(condition_state(cond.condition_id, features, out.coverage, t,
                                                  extraction_failed=bool(failed)))
    except (CallBudgetExhausted, NoProviderAvailable) as exc:
        out.incomplete = f"{type(exc).__name__}: {exc}"[:300]
        return out
    except LLMValidationError as exc:  # a second opinion that failed validation twice
        out.incomplete = f"{type(exc).__name__}: {exc}"[:300]
        return out
    out.gap_result = gap_status([c.state for c in out.conditions])
    out.models = {"extraction": sorted(set(extraction_models)),
                  "second_opinion": sorted(set(opinion_models))}
    return out


def unassessable(gap: GapObject, as_of: date, *, invalid_at_source: bool,
                 conditions_formed: bool) -> GapAssessment:
    """V5: a gap whose quote is not in the source, or without frozen conditions."""
    return GapAssessment(gap=gap, as_of=as_of, gap_result=gap_status(
        [], invalid_at_source=invalid_at_source, conditions_formed=conditions_formed))


def verdict_records(ctx: EngineContext, a: GapAssessment, *, search_rounds: int,
                    notes: Mapping[str, Any]) -> tuple[list[ConditionAssessment],
                                                       GapVerdict | None]:
    """Contract records of a completed assessment (none when the run was incomplete)."""
    if a.incomplete or a.gap_result is None:
        return [], None
    prov = ctx.prov(ENGINE, VERSION)
    assessments = [ConditionAssessment(
        condition_id=c.condition_id, as_of=a.as_of, state=c.state, adequacy=c.adequacy,
        evidence_strength=c.evidence_strength, support_ids=c.support_ids,
        counter_ids=c.counter_ids, nli_scores=c.nli_scores, reason_codes=c.reason_codes,
        rule_version=RULES_VERSION, **prov) for c in a.conditions]
    verdict = GapVerdict(
        gap_id=a.gap.gap_id, as_of=a.as_of, status=a.gap_result.status,
        invalid_at_source=a.gap_result.invalid_at_source,
        assessment_ids=[assessment_id(x) for x in assessments], search_rounds=search_rounds,
        coverage_notes=json.dumps(notes, default=str, sort_keys=True)[:4000],
        rule_version=RULES_VERSION, **prov)
    return assessments, verdict
