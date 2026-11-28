"""Deterministic mock responders for the condition prompts (offline tests and mock runs).

They read the gap statement back out of the prompt and write one condition that keeps its
first specific words without copying the sentence, and a critic note of "ok" per condition.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

_GAP = re.compile(r"^Gap statement: (.*)$", re.M)
_STOP = frozenset("we the a an of to and or in on for with is are was were be this that "
                  "it its our not as at by from future work leave".split())


def mock_condition_drafts(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
    match = _GAP.search(messages[-1]["content"])
    words = [w for w in re.findall(r"[A-Za-z0-9\-]+", match.group(1) if match else "")
             if w.lower() not in _STOP][:6]
    topic = " ".join(words) or "the stated limitation"
    return {"conditions": [{
        "text": f"A later published study reports a measured experimental result on {topic} "
                "and compares it with the source paper's method under the same setting.",
        "scope": topic, "setting": None, "metric": "a measured result",
        "comparison": "the source paper's method", "required": True, "or_group": None}]}


def mock_critic_notes(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
    content = messages[-1]["content"]
    items = json.loads(content.split("CONDITIONS_JSON:\n", 1)[1]) if "CONDITIONS_JSON:" in \
        content else []
    return {"notes": [{"index": i["index"], "checkable": True, "keeps_qualifiers": True,
                       "note": "ok"} for i in items]}


def mock_second_opinion(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
    """Offline second opinion: "partial" always, so mock runs never reach MET by agreement."""
    return {"verdict": "partial", "reason": "mock second opinion"}


def mock_b2_status(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
    return {"status": "UNDETERMINED", "reason": "mock baseline"}
