"""Deterministic mock responder for the E6 schema (offline tests and mock runs): the first
sentence of the first passage as a partial overlap covering the first facet, and a direct
link from the claim to the first gap's first condition. Its quotes always verify."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

_SENTENCE = re.compile(r"[^\s][^.!?]*[.!?]")
_FACETS = re.compile(r"Claim facets: (.*)\n")
_GAPS = re.compile(r"Gaps \(with their closure conditions\):\n(.*?)\n\nPASSAGES_JSON:", re.S)


def mock_anticipation(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
    content = messages[-1]["content"]
    facets = json.loads(m.group(1)) if (m := _FACETS.search(content)) else []
    gaps = json.loads(m.group(1)) if (m := _GAPS.search(content)) else []
    passages = json.loads(content.split("PASSAGES_JSON:\n", 1)[1])
    items = []
    if passages and (s := _SENTENCE.search(passages[0]["text"])) and len(s.group(0)) >= 10:
        items.append({"passage_id": passages[0]["id"], "quote": s.group(0),
                      "overlap": "partial", "facets_covered": facets[:1],
                      "strength": "CLAIMED"})
    links = []
    if gaps and gaps[0]["conditions"]:
        links.append({"gap_id": gaps[0]["id"], "relation": "direct",
                      "condition_ids": [gaps[0]["conditions"][0]["id"]]})
    return {"items": items, "gap_links": links}


def mock_second_opinion_e6(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
    """Mock mode never anticipates: the second opinion is always `partial` (D-183)."""
    return {"verdict": "partial", "difference": "mock second opinion"}
