"""Deterministic mock responder for E1's IdeaDraft schema (keyword rules, no model)."""

import re
from collections.abc import Sequence
from typing import Any

from adapters.mocks.text import content_tokens

DOMAIN_KEYWORDS = {
    "retrieval_augmented_llms": {"retrieval", "retrieved", "rag", "language", "reader",
                                 "tokens", "passage", "question", "answering", "llm"},
    "supply_chain_ml": {"supply", "inventory", "demand", "forecasting", "forecaster",
                        "logistics", "routing", "supplier", "retail", "retailers",
                        "promotions"},
}


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def mock_idea_draft(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
    text = messages[-1]["content"]
    sentences = _sentences(text)
    tokens = content_tokens(text)
    hits = {label: len(tokens & words) for label, words in DOMAIN_KEYWORDS.items()}
    total = sum(hits.values()) or 1
    labels = sorted(((label, n / total) for label, n in hits.items() if n),
                    key=lambda item: -item[1])
    claims = [{"text": s, "facets": sorted(content_tokens(s))[:3]} for s in sentences[1:4]]
    flags = [] if tokens & {"benchmarks", "benchmark", "dataset", "data"} else ["no dataset named"]
    return {
        "claims": claims or [{"text": text, "facets": []}],
        "target_problems": sentences[:1],
        "domain_labels": [{"label": label, "confidence": round(c, 2)} for label, c in labels],
        "ambiguity_flags": flags,
    }
