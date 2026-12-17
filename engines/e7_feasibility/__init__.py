"""E7 feasibility (Addendum 6 B2, D-170): advisory, per idea, never a composite score.

A capped loop (at most `E7Settings.max_rounds` private LLM calls per idea, Groq or local
only) proposes items for the dimensions data, compute, methods, time and risk, each
labelled FACT, CONCLUSION or HYPOTHESIS with its source. `rules.validate` keeps a FACT only
with a verified quote or a measured number and a CONCLUSION only on accepted facts; the
rest become labelled hypotheses. Round 2 sends the rejected items back once, with reasons.
The weight-memory conclusion is computed by `rules`, not the LLM.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

from pydantic import BaseModel, Field

from contracts import EvidenceRecord, FeasibilityProfile, IdeaProfile
from core.config.e6 import E7Settings
from core.llm import CallBudgetExhausted, LLMClient, LLMValidationError, NoProviderAvailable
from core.llm.prompts import load_prompt
from engines.common import EngineContext
from engines.e7_feasibility.rules import (
    RULES_VERSION,
    Item,
    Source,
    dimension_ratings,
    validate,
    weight_memory_conclusions,
)

ENGINE = "e7_feasibility"
VERSION = "1.0.0"
PROMPT = ("e7_feasibility", "v1")
SCHEMA_VERSION = "e7-feasibility-v1"
DIMENSIONS = ("data", "compute", "methods", "time", "risk")
Dimension = Literal["data", "compute", "methods", "time", "risk"]


class FeasibilityItemOut(BaseModel):
    id: str
    dimension: Dimension
    label: Literal["FACT", "CONCLUSION", "HYPOTHESIS"]
    text: str = Field(min_length=5, max_length=500)
    source: str | None = None
    depends_on: list[str] = Field(default_factory=list)


class FeasibilityItems(BaseModel):
    items: list[FeasibilityItemOut] = Field(default_factory=list, max_length=30)


@dataclass
class E7Output:
    profiles: list[FeasibilityProfile] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    items: list[Item] = field(default_factory=list)
    llm_calls: int = 0
    failures: list[str] = field(default_factory=list)


def _quotes(evidence: Sequence[EvidenceRecord], limit: int) -> list[EvidenceRecord]:
    verified = [e for e in evidence if e.quote_verified]
    first = [e for e in verified if "claim=" in (e.rationale or "")]
    rest = [e for e in verified if e not in first and e.evidence_type in (
        "METHOD", "RESULT", "DATASET", "SETTING", "CONTRIBUTION")]
    return list({e.evidence_id: e for e in [*first, *rest]}.values())[:limit]


def _feedback(rejected: Sequence[Item]) -> str:
    if not rejected:
        return ""
    lines = [f"- {i.id} ({i.proposed_label}, {i.dimension}): {i.text} -> rejected: {i.reason}"
             for i in rejected]
    return ("\nThese items from your previous answer could not be accepted as labelled. For "
            "each, return it again with the same id: give a source that states it, or label "
            "it HYPOTHESIS.\n" + "\n".join(lines) + "\n")


_ALIAS = re.compile(r"\b(?:(?:the\s+)?(?:study|paper|source|quote)\s+)?(q\d+)\b",
                    re.IGNORECASE)


def name_sources(text: str, alias: Mapping[str, EvidenceRecord],
                 titles: Mapping[str, str]) -> str:
    """The model sometimes writes the prompt's quote alias into its text ("study q11 achieved
    ..."). Readers cannot resolve q11, so each alias becomes the paper's title in quotes. Text
    only: the item's `source` (what validation checks) is unchanged."""
    def sub(m: re.Match[str]) -> str:
        e = alias.get(m.group(1).lower())
        title = titles.get(e.paper_id) if e is not None else None
        if not title:
            return m.group(0)
        named = f'the paper "{title}"'
        return named[0].upper() + named[1:] if m.group(0)[0].isupper() else named
    return _ALIAS.sub(sub, text)


def assess_feasibility(ctx: EngineContext, idea: IdeaProfile, evidence: Sequence[EvidenceRecord],
                       measurements: Mapping[str, Mapping[str, Any]], llm: LLMClient,
                       s: E7Settings, titles: Mapping[str, str] | None = None) -> E7Output:
    out = E7Output()
    prompt = load_prompt(*PROMPT)
    quotes = _quotes(evidence, s.max_quotes)
    alias = {f"q{i + 1}": e for i, e in enumerate(quotes)}
    sources: dict[str, Source] = {q: Source(q, e.quote, evidence_id=e.evidence_id)
                                  for q, e in alias.items()}
    sources.update({k: Source(k, str(m["value"]), measured=True)
                    for k, m in measurements.items()})
    values = {
        "idea_text": idea.text, "target_vram": f"{s.target_vram_gb:g}",
        "target_ram": f"{s.target_ram_gb:g}",
        "claims_json": json.dumps([{"claim_id": c.claim_id, "text": c.text}
                                   for c in idea.claims], ensure_ascii=False),
        "measurements_json": json.dumps({k: f"{m['value']} {m.get('unit', '')}".strip()
                                         for k, m in measurements.items()}, ensure_ascii=False),
        "quotes_json": json.dumps([{"id": q, "quote": e.quote} for q, e in alias.items()],
                                  ensure_ascii=False, indent=1)}
    merged: dict[str, Item] = {}
    validated: list[Item] = []
    model: str | None = None
    rounds = 0
    feedback = ""
    while rounds < s.max_rounds:
        rounds += 1
        out.llm_calls += 1
        try:
            result = llm.structured(
                [{"role": "user", "content": prompt.render(feedback=feedback, **values)}],
                FeasibilityItems, schema_version=SCHEMA_VERSION, temperature=0.0, role="bulk",
                sensitivity="private", prompt=prompt, max_tokens=3000)
        except (CallBudgetExhausted, NoProviderAvailable, LLMValidationError) as exc:
            out.failures.append(f"round {rounds}: {type(exc).__name__}: {exc}"[:300])
            break
        model = f"{result.provider}/{result.model}"
        for x in result.value.items:
            if x.id in merged or len(merged) < s.max_items:
                merged[x.id] = Item(x.id, x.dimension, x.label, x.text, x.source,
                                    tuple(x.depends_on))
        validated = validate(list(merged.values()), sources)
        rejected = [i for i in validated if i.reason is not None]
        if not rejected:
            break
        feedback = _feedback(rejected)
    if titles:
        validated = [replace(i, text=name_sources(i.text, alias, titles)) for i in validated]
    items = [*validated, *weight_memory_conclusions(validated, sources, vram_key="m:vram_gb")]
    out.items = items
    ratings = dimension_ratings(items, DIMENSIONS)
    cited = list(dict.fromkeys(sources[i.source].evidence_id for i in items
                               if i.label == "FACT" and i.source and sources[i.source].evidence_id))
    note = (" Assessed once for the whole idea; the same profile is given to every claim."
            if len(idea.claims) > 1 else "")
    for claim in idea.claims:
        out.profiles.append(FeasibilityProfile(
            claim_id=claim.claim_id,
            ratings={d: {"rating": r, "rationale": text + note}
                     for d, (r, text) in ratings.items()},
            evidence_ids=[e for e in cited if e], **ctx.prov(ENGINE, VERSION)))
    out.details = {
        "engine": ENGINE, "subject_id": idea.idea_id, "label": None,
        "rules_version": RULES_VERSION, "rounds": rounds, "model": model,
        "failures": out.failures, "settings": s.model_dump(),
        "items": [asdict(i) for i in items],
        "ratings": {d: {"rating": r, "rationale": t} for d, (r, t) in ratings.items()},
        "measurements": {k: dict(v) for k, v in measurements.items()},
        "sources": {q: {"evidence_id": e.evidence_id, "paper_id": e.paper_id,
                        "quote": e.quote, "char_start": e.char_start, "char_end": e.char_end,
                        "quote_verified": e.quote_verified} for q, e in alias.items()},
        "prompt": f"{PROMPT[0]}/{prompt.version}+{prompt.sha256[:12]}"}
    return out
