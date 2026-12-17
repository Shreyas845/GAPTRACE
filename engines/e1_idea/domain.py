"""E1 domain label for routing (docs/DOMAIN_EXPANSION_LOG.md, prompt e1_domain/v1).

A separate, versioned prompt so the run's own E1 prompt (e1_formalize/v1, labels scm, nlp or
other) and its cached answers stay valid for every earlier run and offline replay. The labels
are the registry's domain names (data/snapshots/domains.yaml) plus "other". The prompt
contains the idea text, so the call is private (Groq or the local model only). The label is a
feature for routing; it assigns no status.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import BaseModel, Field

from core.llm import (
    CallBudgetExhausted,
    LLMClient,
    LLMValidationError,
    NoProviderAvailable,
    load_prompt,
)

PROMPT_NAME, PROMPT_VERSION_ID = "e1_domain", "v1"
PROMPT_VERSION = f"{PROMPT_NAME}/{PROMPT_VERSION_ID}"
SCHEMA_VERSION = "e1-domain-v1"
OTHER = "other"


class DomainOutput(BaseModel):
    domain: str = Field(min_length=2, max_length=64)
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=400)


@dataclass(frozen=True)
class DomainLabel:
    domain: str          # a registry domain name or "other"
    confidence: float
    method: str          # llm, or none (no LLM answer: the router falls back to embeddings)
    reason: str = ""


def render_domains(descriptions: Mapping[str, str]) -> str:
    return "\n".join(f"- {name}: {desc}" for name, desc in descriptions.items())


def classify_domain(text: str, descriptions: Mapping[str, str],
                    llm: LLMClient | None) -> DomainLabel:
    """The LLM's label, or `other` with confidence 0 and method `none` when there is no
    usable answer (an unknown name counts as no answer)."""
    if llm is None:
        return DomainLabel(OTHER, 0.0, "none", "no LLM configured")
    prompt = load_prompt(PROMPT_NAME, PROMPT_VERSION_ID)
    try:
        result = llm.structured(
            [{"role": "user", "content": prompt.render(domains=render_domains(descriptions),
                                                        idea_text=text)}],
            DomainOutput, schema_version=SCHEMA_VERSION, temperature=0.0, role="bulk",
            sensitivity="private", prompt=prompt, max_tokens=300)
    except CallBudgetExhausted:
        raise
    except (LLMValidationError, NoProviderAvailable) as exc:
        return DomainLabel(OTHER, 0.0, "none", f"{type(exc).__name__}")
    out = result.value
    name = out.domain.strip().lower()
    if name != OTHER and name not in descriptions:
        return DomainLabel(OTHER, 0.0, "none", f"unknown label {out.domain!r}")
    return DomainLabel(name, round(out.confidence, 3), "llm", out.reason[:200])


__all__ = ["OTHER", "PROMPT_VERSION", "DomainLabel", "classify_domain", "render_domains"]
