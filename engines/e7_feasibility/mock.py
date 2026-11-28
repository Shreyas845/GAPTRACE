"""Deterministic mock responder for the E7 schema (offline tests and mock runs): one
measured fact, one conclusion on it, one unsourced "fact" (which the rules demote) and one
hypothesis per other dimension."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

_MEASURED = re.compile(r"Measurements on this machine:\n(.*?)\n\nQuotes", re.S)


def mock_feasibility(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
    content = messages[-1]["content"]
    measured = json.loads(m.group(1)) if (m := _MEASURED.search(content)) else {}
    items: list[dict[str, Any]] = []
    if "m:vram_gb" in measured:
        items.append({"id": "i1", "dimension": "compute", "label": "FACT",
                      "text": f"The GPU has {measured['m:vram_gb']} of memory.",
                      "source": "m:vram_gb", "depends_on": []})
        items.append({"id": "i2", "dimension": "compute", "label": "CONCLUSION",
                      "text": "Models whose weights exceed this memory need offloading.",
                      "source": None, "depends_on": ["i1"]})
    items.append({"id": "i3", "dimension": "data", "label": "FACT",
                  "text": "Public datasets exist for this task.", "source": None,
                  "depends_on": []})
    for n, dim in enumerate(("methods", "time", "risk"), start=4):
        items.append({"id": f"i{n}", "dimension": dim, "label": "HYPOTHESIS",
                      "text": f"The {dim} needs are not stated in the sources given.",
                      "source": None, "depends_on": []})
    return {"items": items}
