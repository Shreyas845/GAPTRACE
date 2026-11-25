"""Deterministic mock responder for E1Output, built from the rule-based baseline."""

import re
from collections.abc import Sequence
from typing import Any

from engines.e1_idea.baseline import keyword_domain, keyword_queries, sentence_claims

_IDEA = re.compile(r"<<<\n(.*)\n>>>", re.S)


def mock_e1_output(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
    match = _IDEA.search(messages[-1]["content"])
    text = match.group(1) if match else messages[-1]["content"]
    claims = sentence_claims(text)
    domain, confidence = keyword_domain(text)
    return {
        "domain": domain, "domain_confidence": confidence,
        "claims": [{"text": c.text, "span": c.text, "claim_type": c.claim_type,
                    "facets": c.facets} for c in claims],
        "target_problems": [c.text for c in claims if c.claim_type == "problem"][:2],
        "search_queries": keyword_queries(text),
        "constraints": None, "ambiguity_flags": [],
    }
