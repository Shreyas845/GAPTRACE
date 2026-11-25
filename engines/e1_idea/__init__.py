"""E1 idea formalization (Addendum 3 Part C). E1 only proposes (C8).

The LLM proposes 3-8 atomic claims, each with the exact idea-text span it came from; a
claim whose span is not in the idea text is dropped and counted. The prompt contains the
user's idea, so it is private and never routed to Google AI Studio (C4). Without an LLM, or
when the LLM output fails validation twice, the rule-based baseline is used instead.

IdeaProfile has no fields for claim type, span or search queries (proposed in
docs/CONTRACT_PROPOSALS.md); until v1.1 they live in IdeaProfile.constraints["e1"].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from contracts import IdeaProfile
from core.llm import (
    CallBudgetExhausted,
    LLMClient,
    LLMValidationError,
    NoProviderAvailable,
    load_prompt,
)
from core.provenance import claim_id, idea_id
from engines.common import EngineContext
from engines.e1_idea.baseline import (
    MAX_QUERIES,
    keyword_domain,
    keyword_queries,
    sentence_claims,
)
from engines.e4_evidence.quotes import locate_quote

ENGINE = "e1_idea"
VERSION = "0.3.0"
PROMPT_NAME, PROMPT_VERSION_ID = "e1_formalize", "v1"
PROMPT_VERSION = f"{PROMPT_NAME}/{PROMPT_VERSION_ID}"
SCHEMA_VERSION = "e1-output-v1"

ClaimType = Literal["problem", "mechanism", "contribution", "evaluation_setting"]


class ClaimItem(BaseModel):
    text: str = Field(min_length=3)
    span: str = Field(min_length=3)
    claim_type: ClaimType
    facets: list[str] = Field(default_factory=list, max_length=6)


class IdeaConstraints(BaseModel):
    data: str | None = None
    compute: str | None = None
    expertise: str | None = None


class E1Output(BaseModel):
    domain: Literal["scm", "nlp", "other"]
    domain_confidence: float = Field(ge=0.0, le=1.0)
    claims: list[ClaimItem] = Field(min_length=3, max_length=8)
    target_problems: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list, max_length=MAX_QUERIES)
    constraints: IdeaConstraints | None = None
    ambiguity_flags: list[str] = Field(default_factory=list)


@dataclass
class E1Result:
    profile: IdeaProfile
    method: str
    queries: list[str]
    dropped_claims: int = 0
    llm_failure: str | None = None
    provider: str | None = None
    model: str | None = None


def _profile(ctx: EngineContext, text: str, claims: list[tuple[str, int, int, str, list[str]]],
             *, domain: str, confidence: float, target_problems: list[str], queries: list[str],
             constraints: IdeaConstraints | None, flags: list[str], meta: dict[str, Any],
             is_mock: bool) -> IdeaProfile:
    iid = idea_id(text)
    records, types, spans = [], {}, {}
    for claim_text, start, end, kind, facets in claims:
        cid = claim_id(iid, claim_text)
        records.append({"claim_id": cid, "text": claim_text, "facets": facets})
        types[cid], spans[cid] = kind, [start, end]
    base = (constraints or IdeaConstraints()).model_dump()
    return IdeaProfile(
        idea_id=iid, text=text,
        constraints={**base, "e1": {**meta, "claim_types": types, "claim_spans": spans,
                                    "search_queries": queries}},
        claims=records, target_problems=target_problems,
        domain_labels=[{"label": domain, "confidence": confidence}], ambiguity_flags=flags,
        **ctx.prov(ENGINE, VERSION) | {"is_mock": is_mock})


def baseline_formalize(ctx: EngineContext, text: str, reason: str | None = None) -> E1Result:
    claims = sentence_claims(text)
    domain, confidence = keyword_domain(text)
    queries = keyword_queries(text)
    flags = [] if any(c.claim_type == "evaluation_setting" for c in claims) else \
        ["no evaluation setting stated"]
    profile = _profile(
        ctx, text, [(c.text, c.start, c.end, c.claim_type, c.facets) for c in claims],
        domain=domain, confidence=confidence,
        target_problems=[c.text for c in claims if c.claim_type == "problem"][:2],
        queries=queries, constraints=None, flags=flags,
        meta={"method": "rule_baseline", "prompt": None, "dropped_claims": 0,
              "fallback_reason": reason}, is_mock=ctx.is_mock)
    return E1Result(profile, "rule_baseline", queries, llm_failure=reason)


def formalize_idea(ctx: EngineContext, text: str, llm: LLMClient | None) -> E1Result:
    if llm is None:
        return baseline_formalize(ctx, text, "no LLM configured")
    prompt = load_prompt(PROMPT_NAME, PROMPT_VERSION_ID)
    try:
        result = llm.structured([{"role": "user", "content": prompt.render(idea_text=text)}],
                                E1Output, schema_version=SCHEMA_VERSION, temperature=0.0,
                                role="bulk", sensitivity="private", prompt=prompt,
                                max_tokens=2500)
    except CallBudgetExhausted:
        raise
    except LLMValidationError:
        return baseline_formalize(ctx, text, "LLM output failed validation twice")
    except NoProviderAvailable as exc:
        return baseline_formalize(ctx, text, f"no provider: {exc}")
    out = result.value
    kept: list[tuple[str, int, int, str, list[str]]] = []
    dropped = 0
    for claim in out.claims:
        found = locate_quote(text, claim.span)
        if found is None:
            dropped += 1
            continue
        kept.append((claim.text, found[0], found[1], claim.claim_type, claim.facets))
    if not kept:
        return baseline_formalize(ctx, text, "no LLM claim span was found in the idea text")
    queries = [q.strip() for q in out.search_queries if q.strip()][:MAX_QUERIES]
    profile = _profile(
        ctx, text, kept, domain=out.domain, confidence=out.domain_confidence,
        target_problems=out.target_problems, queries=queries, constraints=out.constraints,
        flags=out.ambiguity_flags,
        meta={"method": "llm", "prompt": prompt.ref, "dropped_claims": dropped,
              "provider": result.provider, "model": result.model},
        is_mock=ctx.is_mock or result.is_mock)
    return E1Result(profile, "llm", queries, dropped, None, result.provider, result.model)
