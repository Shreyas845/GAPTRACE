"""E6 idea alignment (Addendum 6 B1, D-163).

Per claim: the run's COMPETITOR papers available on or before the as_of are read (their
passages reranked against the claim, E4-quoted passages first); one private LLM call
(Groq or local only) returns features: verbatim quotes with overlap, facets and strength,
and the claim's relation to each verified gap. Quotes are verified against the canonical
text; NLI of each quote sentence against the claim is a further feature. Labels come only
from `engines.e6_align.rules`. Similarity only orders the closest work; it never anticipates.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

from adapters.nli import NLIModel
from adapters.reranker import Reranker
from contracts import (
    Chunk,
    ClaimAssessment,
    ClosureCondition,
    EvidenceRecord,
    GapObject,
    GapVerdict,
    IdeaProfile,
    PaperRecord,
    PaperRole,
)
from contracts.enums import Anticipation, EvidenceType, GapAlignment, GapOutcome
from contracts.enums import PaperRole as Role
from core.config.e6 import E6Thresholds
from core.llm import CallBudgetExhausted, LLMClient, LLMValidationError, NoProviderAvailable
from core.llm.prompts import load_prompt
from engines.common import EngineContext
from engines.e4_evidence.quotes import MATCHER_VERSION
from engines.e4_evidence.roles import PRIVATE_BATCH_CHARS, E4Stats, QuoteVerifier
from engines.e5_verify.rules import is_caption
from engines.e5_verify.verify import quote_premise
from engines.e6_align.rules import (
    RULES_VERSION,
    AnticipationFeature,
    AnticipationResult,
    E6Coverage,
    GapLink,
    anticipation,
    gap_alignment,
    needs_second_opinion,
)

ENGINE = "e6_align"
VERSION = "1.2.0"
PROMPT = ("e6_anticipation", "v1")
SCHEMA_VERSION = "e6-anticipation-v1"
SECOND_PROMPT = ("e6_second_opinion", "v1")
SECOND_SCHEMA_VERSION = "e6-second-opinion-v1"
CLOSEST_WORK_LIMIT = 3
MAX_PASSAGES_PER_PAPER = 3
# One call's passages plus the gap list, in characters (D-178): with the instructions, the
# schema and MAX_TOKENS it stays under an 8000 tokens-per-minute request limit.
BATCH_CHARS = 12_000
MAX_TOKENS = 2500
UNDETERMINED_PREFIX = "UNDETERMINED: "


class AnticipationItem(BaseModel):
    passage_id: str
    quote: str = Field(min_length=10)
    overlap: Literal["full", "partial", "none"]
    facets_covered: list[str] = Field(default_factory=list)
    strength: Literal["DEMONSTRATED", "CLAIMED", "PROPOSED"]


class GapLinkItem(BaseModel):
    gap_id: str
    relation: Literal["direct", "enabling", "none"]
    condition_ids: list[str] = Field(default_factory=list)


class SecondOpinionAnswer(BaseModel):
    verdict: Literal["full", "partial", "none"]
    difference: str = ""


class AnticipationAnswer(BaseModel):
    items: list[AnticipationItem] = Field(default_factory=list, max_length=20)
    gap_links: list[GapLinkItem] = Field(default_factory=list, max_length=20)


@dataclass(frozen=True)
class PriorArt:
    """Access to the candidate papers' text and dates (the snapshot retriever in a run)."""
    chunks_of: Callable[[str], list[Chunk]]
    text_of: Callable[[str], str | None]
    available_of: Callable[[str], date | None]
    full_text_of: Callable[[str], bool]


@dataclass
class E6Output:
    claims: list[ClaimAssessment] = field(default_factory=list)
    evidence: list[EvidenceRecord] = field(default_factory=list)
    details: list[dict[str, Any]] = field(default_factory=list)
    llm_calls: int = 0
    failures: list[str] = field(default_factory=list)


def anticipation_label(label: str) -> Anticipation:
    """The contract value (D-163): UNDETERMINED is carried as NONE_FOUND_IN_SCOPE with a
    search_scope starting "UNDETERMINED:"; read the label back with `internal_label`."""
    return Anticipation.NONE_FOUND_IN_SCOPE if label == "UNDETERMINED" else Anticipation(label)


def internal_label(record: ClaimAssessment) -> str:
    if (record.search_scope or "").startswith(UNDETERMINED_PREFIX):
        return "UNDETERMINED"
    return str(Anticipation(record.anticipation).value)


def _candidates(roles: Sequence[PaperRole], papers: Mapping[str, PaperRecord],
                limit: int) -> list[str]:
    ids = [r.paper_id for r in roles if r.role == Role.COMPETITOR.value and r.paper_id in papers]
    return list(dict.fromkeys(ids))[:limit]


def _gap_payload(gaps: Sequence[GapObject], conditions: Sequence[ClosureCondition],
                 gap_evidence: Mapping[str, EvidenceRecord]
                 ) -> tuple[str, dict[str, str], dict[str, str]]:
    gap_alias: dict[str, str] = {}
    cond_alias: dict[str, str] = {}
    payload = []
    for i, gap in enumerate(gaps, start=1):
        gid = f"g{i}"
        gap_alias[gid] = gap.gap_id
        conds = []
        for c in (c for c in conditions if c.gap_id == gap.gap_id):
            cid = f"c{len(cond_alias) + 1}"
            cond_alias[cid] = c.condition_id
            conds.append({"id": cid, "text": c.text})
        quote = next((gap_evidence[e].quote for e in gap.evidence_ids if e in gap_evidence), "")
        payload.append({"id": gid, "gap": gap.statement, "source_quote": quote,
                        "conditions": conds})
    return json.dumps(payload, ensure_ascii=False, indent=1), gap_alias, cond_alias


def _pick_passages(claim_text: str, papers: Sequence[str], prior: PriorArt,
                   reranker: Reranker, quoted: set[str], k: int
                   ) -> tuple[list[tuple[str, Chunk]], dict[str, float]]:
    pool = [(pid, c) for pid in papers for c in prior.chunks_of(pid)]
    if not pool:
        return [], {}
    scores = reranker.score(claim_text, [c.text for _, c in pool])
    best: dict[str, float] = {}
    for (pid, _c), s in zip(pool, scores, strict=True):
        best[pid] = max(best.get(pid, float("-inf")), s)
    order = sorted(range(len(pool)), key=lambda i: (pool[i][1].chunk_id not in quoted,
                                                    -scores[i], pool[i][1].chunk_id))
    chosen: list[tuple[str, Chunk]] = []
    per_paper: dict[str, int] = {}
    size = 0
    for i in order:
        pid, chunk = pool[i]
        if per_paper.get(pid, 0) >= MAX_PASSAGES_PER_PAPER:
            continue
        if chosen and size + len(chunk.text) > PRIVATE_BATCH_CHARS:
            continue
        chosen.append((pid, chunk))
        per_paper[pid] = per_paper.get(pid, 0) + 1
        size += len(chunk.text)
        if len(chosen) >= k:
            break
    return chosen, best


def assess_claims(ctx: EngineContext, idea: IdeaProfile, gaps: Sequence[GapObject],
                  conditions: Sequence[ClosureCondition], verdicts: Sequence[GapVerdict],
                  papers: Mapping[str, PaperRecord], roles: Sequence[PaperRole],
                  competitor_evidence: Sequence[EvidenceRecord],
                  gap_evidence: Mapping[str, EvidenceRecord], prior: PriorArt,
                  llm: LLMClient, nli: NLIModel, reranker: Reranker, t: E6Thresholds, *,
                  max_candidates: int = 8, batch_chars: int = BATCH_CHARS) -> E6Output:
    out = E6Output()
    prompt = load_prompt(*PROMPT)
    extractor = f"e6-anticipation/{prompt.version}+{prompt.sha256[:8]}+{MATCHER_VERSION}"
    statuses: dict[str, str | None] = {g.gap_id: None for g in gaps}
    for v in verdicts:
        statuses[v.gap_id] = str(v.status)
    frozen_by_gap = {g.gap_id: {c.condition_id for c in conditions if c.gap_id == g.gap_id}
                     for g in gaps}
    gaps_json, gap_alias, cond_alias = _gap_payload(gaps, conditions, gap_evidence)

    candidates = _candidates(roles, papers, max_candidates)
    dated = [p for p in candidates if (d := prior.available_of(p)) is not None and d <= ctx.as_of]
    undated = sum(1 for p in candidates if prior.available_of(p) is None)
    later = len(candidates) - len(dated) - undated
    full_text = sum(1 for p in dated if prior.full_text_of(p))

    for claim in idea.claims:
        quoted = {e.chunk_id for e in competitor_evidence
                  if f"claim={claim.claim_id}" in (e.rationale or "")}
        picked, closeness = _pick_passages(claim.text, dated, prior, reranker,
                                           quoted, t.passages_per_claim)
        alias = {f"p{i + 1}": pc for i, pc in enumerate(picked)}
        answer: AnticipationAnswer | None = None
        failure: str | None = None
        model: str | None = None
        if picked or gaps:
            answer, model, failure = _ask(llm, prompt, claim, alias, papers, gaps_json, t,
                                          batch_chars - len(gaps_json),
                                          out)
            if failure:
                out.failures.append(f"{claim.claim_id}: {failure}")

        stats = E4Stats(papers=len({pid for pid, _ in picked}))
        verifiers: dict[str, QuoteVerifier] = {}
        features: list[AnticipationFeature] = []
        found: list[tuple[AnticipationItem, str | None, Chunk]] = []
        for item in (answer.items if answer else []):
            if item.passage_id not in alias or item.overlap == "none":
                continue
            pid, chunk = alias[item.passage_id]
            if pid not in verifiers:
                verifiers[pid] = QuoteVerifier(
                    ctx, papers[pid], prior.chunks_of(pid), prior.text_of, stats, extractor,
                    not prior.full_text_of(pid), engine=ENGINE, version=VERSION)
            eid = verifiers[pid].add(chunk, item.quote, EvidenceType.METHOD,
                                     f"e6 overlap={item.overlap}; strength={item.strength}; "
                                     f"claim={claim.claim_id}", 0.5)
            found.append((item, eid, chunk))
        records = {e.evidence_id: e for v in verifiers.values() for e in v.records.values()}
        premise_list = [_premise(records[eid], chunk) for _i, eid, chunk in found
                        if eid is not None]  # one per found item, in order (NLI scores align)
        premises = {eid: _premise(records[eid], chunk) for _i, eid, chunk in found
                    if eid is not None}
        scores = (iter(nli.predict([(p, claim.text) for p in premise_list])) if premise_list
                  else iter(()))
        for item, eid, chunk in found:
            pid = chunk.paper_id
            features.append(AnticipationFeature(
                paper_id=pid, evidence_id=eid, quote_verified=eid is not None,
                overlap=item.overlap, strength=item.strength,
                facets_covered=tuple(item.facets_covered),
                available_date=prior.available_of(pid),
                entailment=next(scores).entailment if eid is not None else None,
                abstract_only=not prior.full_text_of(pid),
                caption=eid is not None and (is_caption(records[eid].quote)
                                             or is_caption(premises[eid]))))
        features, opinions = _second_opinions(llm, claim, features, records, papers,
                                              {eid: chunk for _i, eid, chunk in found
                                               if eid is not None}, t, out)
        coverage = E6Coverage(candidate_papers=len(dated), full_text_papers=full_text,
                              excluded_undated=undated, excluded_after_as_of=later,
                              extraction_failed=failure is not None)
        ant = anticipation(features, claim.facets, coverage, ctx.as_of, t)
        links = [GapLink(gap_alias[x.gap_id], x.relation,
                         tuple(cond_alias[c] for c in x.condition_ids if c in cond_alias))
                 for x in (answer.gap_links if answer else []) if x.gap_id in gap_alias]
        aligned = gap_alignment(links, frozen_by_gap, statuses)
        cited = [e for e in ant.evidence_ids if e in records]
        out.evidence += [records[e] for e in cited]
        closest = [p for p, _s in sorted(closeness.items(), key=lambda kv: -kv[1])]
        scope = (f"{len(dated)} candidate paper(s) ({full_text} with full text) from the run's "
                 f"COMPETITOR set in snapshot {ctx.corpus_snapshot_id}, available on or before "
                 f"{ctx.as_of}; {undated} undated and {later} later paper(s) excluded; "
                 f"{len(picked)} passage(s) read for this claim")
        if ant.label == "UNDETERMINED":
            scope = f"{UNDETERMINED_PREFIX}{', '.join(ant.reason_codes)}. {scope}"
        record = ClaimAssessment(
            claim_id=claim.claim_id, anticipation=anticipation_label(ant.label),
            anticipating_paper_ids=ant.paper_ids if ant.label in (
                "ANTICIPATED", "PARTIALLY_ANTICIPATED") else [],
            gap_alignment=GapAlignment(aligned.alignment),
            aligned_condition_ids=aligned.condition_ids,
            gap_outcome=GapOutcome(aligned.outcome),
            closest_work_ids=closest[:CLOSEST_WORK_LIMIT], search_scope=scope,
            **ctx.prov(ENGINE, VERSION))
        out.claims.append(record)
        out.details.append({**_details(claim.claim_id, ant, aligned, features, records, links,
                                       coverage, gaps, gap_evidence, stats, model, failure,
                                       prompt.version, prompt.sha256, t),
                            "second_opinions": opinions,
                            # Best cross-encoder score of the claim against any chunk of its
                            # closest paper (orders closest work; never a label input).
                            "closest_score": max(closeness.values()) if closeness else None})
    return out


def _batches(alias: Mapping[str, tuple[str, Chunk]], max_chars: int) -> list[list[str]]:
    """Consecutive passage IDs whose text stays under max_chars (one passage at least)."""
    out: list[list[str]] = []
    size = 0
    for a, (_pid, c) in alias.items():
        if out and size + len(c.text) <= max_chars:
            out[-1].append(a)
            size += len(c.text)
        else:
            out.append([a])
            size = len(c.text)
    return out or [[]]


def _ask(llm: LLMClient, prompt: Any, claim: Any, alias: Mapping[str, tuple[str, Chunk]],
         papers: Mapping[str, PaperRecord], gaps_json: str, t: E6Thresholds, max_chars: int,
         out: E6Output) -> tuple[AnticipationAnswer | None, str | None, str | None]:
    """One private call per size-bounded batch of passages (D-178); passage IDs are global,
    so every item maps back to its passage. Items and gap links of the answered batches are
    merged; a failed batch is reported (the rule then never gives NONE_FOUND_IN_SCOPE)."""
    items: list[AnticipationItem] = []
    links: dict[tuple[str, str, tuple[str, ...]], GapLinkItem] = {}
    models: list[str] = []
    failures: list[str] = []
    for batch in _batches(alias, max_chars):
        passages_json = json.dumps(
            [{"id": a, "paper": papers[alias[a][0]].title, "section": alias[a][1].section,
              "text": alias[a][1].text} for a in batch], ensure_ascii=False, indent=1)
        content = prompt.render(claim_text=claim.text,
                                facets_json=json.dumps(claim.facets, ensure_ascii=False),
                                gaps_json=gaps_json, passages_json=passages_json,
                                max_items=str(t.max_items))
        out.llm_calls += 1
        try:
            result = llm.structured([{"role": "user", "content": content}],
                                    AnticipationAnswer, schema_version=SCHEMA_VERSION,
                                    temperature=0.0, role="bulk", sensitivity="private",
                                    prompt=prompt, max_tokens=MAX_TOKENS)
        except (CallBudgetExhausted, NoProviderAvailable, LLMValidationError) as exc:
            failures.append(f"{type(exc).__name__}: {exc}"[:300])
            continue
        allowed = set(batch)
        items += [x for x in result.value.items if x.passage_id in allowed]
        for x in result.value.gap_links:
            links.setdefault((x.gap_id, x.relation, tuple(x.condition_ids)), x)
        models.append(f"{result.provider}/{result.model}")
    if not models:
        return None, None, "; ".join(failures) or None
    answer = AnticipationAnswer.model_construct(items=items, gap_links=list(links.values()))
    return answer, ", ".join(sorted(set(models))), "; ".join(failures) or None


def _second_opinions(llm: LLMClient, claim: Any, features: list[AnticipationFeature],
                     records: Mapping[str, EvidenceRecord], papers: Mapping[str, PaperRecord],
                     chunks: Mapping[str, Chunk], t: E6Thresholds, out: E6Output
                     ) -> tuple[list[AnticipationFeature], list[dict[str, Any]]]:
    """e6-rules-2 (D-183): one private call per would-be ANTICIPATED quote (the best
    `max_second_opinions` by entailment) asks whether the passage does the whole claim.
    Private calls stay on Groq or a local model (D-174), so this is a second, narrower
    prompt, not a second provider. A failed call leaves the opinion missing, which never
    anticipates."""
    asked = sorted((f for f in features if needs_second_opinion(f, claim.facets, t)),
                   key=lambda f: -(f.entailment or 0.0))[:t.max_second_opinions]
    if not asked:
        return features, []
    prompt = load_prompt(*SECOND_PROMPT)
    verdicts: dict[str, str] = {}
    log: list[dict[str, Any]] = []
    for f in asked:
        assert f.evidence_id is not None
        record = records[f.evidence_id]
        content = prompt.render(claim_text=claim.text,
                                facets_json=json.dumps(claim.facets, ensure_ascii=False),
                                paper_title=papers[f.paper_id].title, quote=record.quote,
                                passage=chunks[f.evidence_id].text)
        out.llm_calls += 1
        try:
            result = llm.structured([{"role": "user", "content": content}],
                                    SecondOpinionAnswer, schema_version=SECOND_SCHEMA_VERSION,
                                    temperature=0.0, role="second_opinion",
                                    sensitivity="private", prompt=prompt, max_tokens=1000)
        except (CallBudgetExhausted, NoProviderAvailable, LLMValidationError) as exc:
            log.append({"evidence_id": f.evidence_id, "verdict": None,
                        "failure": f"{type(exc).__name__}: {exc}"[:200]})
            continue
        verdicts[f.evidence_id] = result.value.verdict
        log.append({"evidence_id": f.evidence_id, "verdict": result.value.verdict,
                    "difference": result.value.difference,
                    "model": f"{result.provider}/{result.model}",
                    "prompt": f"{SECOND_PROMPT[0]}/{prompt.version}+{prompt.sha256[:12]}"})
    return [replace(f, second_opinion=verdicts.get(f.evidence_id or ""))
            for f in features], log


def _premise(record: EvidenceRecord, chunk: Chunk) -> str:
    rel_start = record.char_start - chunk.char_start
    rel_end = record.char_end - chunk.char_start
    if 0 <= rel_start <= rel_end <= len(chunk.text) \
            and chunk.text[rel_start:rel_end] == record.quote:
        return quote_premise(chunk.text, rel_start, rel_end)
    return record.quote


def _details(claim_id: str, ant: AnticipationResult, aligned: Any,
             features: Sequence[AnticipationFeature], records: Mapping[str, EvidenceRecord],
             links: Sequence[GapLink], coverage: E6Coverage, gaps: Sequence[GapObject],
             gap_evidence: Mapping[str, EvidenceRecord], stats: E4Stats, model: str | None,
             failure: str | None, prompt_version: str, prompt_sha: str,
             t: E6Thresholds) -> dict[str, Any]:
    def quote(eid: str) -> dict[str, Any]:
        e = records[eid]
        return {"evidence_id": eid, "paper_id": e.paper_id, "chunk_id": e.chunk_id,
                "quote": e.quote, "char_start": e.char_start, "char_end": e.char_end,
                "quote_verified": e.quote_verified}

    aligned_gaps = [g for g in gaps if g.gap_id in aligned.gap_ids]
    return {
        "engine": ENGINE, "claim_id": claim_id, "label": ant.label,
        "reason_codes": ant.reason_codes, "rules_version": RULES_VERSION,
        "thresholds": t.model_dump(), "anticipating_paper_ids": ant.paper_ids,
        "evidence": [quote(e) for e in ant.evidence_ids if e in records],
        "features": [{**asdict(f), "available_date": f.available_date} for f in features],
        "gap_links": [asdict(x) for x in links],
        "alignment": {"label": aligned.alignment, "gap_ids": aligned.gap_ids,
                      "condition_ids": aligned.condition_ids, "outcome": aligned.outcome,
                      "reason_codes": aligned.reason_codes,
                      "gap_quotes": [{"gap_id": g.gap_id, **quote_of(gap_evidence, e)}
                                     for g in aligned_gaps for e in g.evidence_ids
                                     if e in gap_evidence]},
        "coverage": asdict(coverage),
        "quotes": {"proposed": stats.proposed, "verified": stats.verified,
                   "dropped_unverified": stats.dropped_unverified},
        "model": model, "failure": failure,
        "prompt": f"{PROMPT[0]}/{prompt_version}+{prompt_sha[:12]}",
    }


def quote_of(evidence: Mapping[str, EvidenceRecord], eid: str) -> dict[str, Any]:
    e = evidence[eid]
    return {"evidence_id": eid, "paper_id": e.paper_id, "quote": e.quote,
            "char_start": e.char_start, "char_end": e.char_end,
            "quote_verified": e.quote_verified}
