"""Deterministic mock responders for the E4 schemas (offline tests and mock runs).

They read the passages back out of the prompt and quote whole sentences, so their quotes
always verify; the real LLM path is exercised by the unit tests with crafted answers.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from engines.e4_evidence.roles import GAP_CUES

_SENTENCE = re.compile(r"[^\s][^.!?]*[.!?]")
_RESULT = re.compile(r"\b(we show|reduces|improves|stays within)\b", re.I)
_CLAIMS = re.compile(r"Idea claims:\n(.*?)\n\nPaper:", re.S)


def _passages(messages: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    content = messages[-1]["content"]
    data: list[dict[str, Any]] = json.loads(content.split("PASSAGES_JSON:\n", 1)[1])
    return data


def mock_gap_items(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
    items = [{"passage_id": p["id"], "quote": s.group(0), "gap_type": "EXPLICIT",
              "restatement": s.group(0)[:80], "confidence": 0.5}
             for p in _passages(messages) for s in _SENTENCE.finditer(p["text"])
             if GAP_CUES.search(s.group(0)) and len(s.group(0)) >= 10]
    return {"items": items[:20]}


def mock_competitor_items(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
    match = _CLAIMS.search(messages[-1]["content"])
    claims = json.loads(match.group(1)) if match else []
    if not claims:
        return {"items": []}
    items = []
    for p in _passages(messages):
        first = _SENTENCE.search(p["text"])
        if first and first.group(0).startswith("We ") and len(first.group(0)) >= 10:
            items.append({"claim_id": claims[0]["claim_id"], "passage_id": p["id"],
                          "quote": first.group(0), "evidence_type": "CONTRIBUTION",
                          "strength": "CLAIMED", "confidence": 0.5})
    return {"items": items[:30]}


def mock_closure_items(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
    items = [{"passage_id": p["id"], "quote": s.group(0), "strength": "DEMONSTRATED",
              "describes_source_paper": False, "confidence": 0.5}
             for p in _passages(messages) for s in _SENTENCE.finditer(p["text"])
             if _RESULT.search(s.group(0))]
    return {"items": items[:20]}
