"""E7 rules (Addendum 6 B2, D-170): the only code that decides an item's final label.

FACT needs a source: a verified quote (passed in as a Source with an evidence ID) or a
measured number; every number in the fact's text must appear in that source. CONCLUSION
needs at least one fact, and every fact it rests on must have been accepted. Anything else
is relabelled HYPOTHESIS with the reason. The weight-memory conclusion is computed here,
not by the LLM. Ratings say how each dimension is supported; there is no composite score.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

RULES_VERSION = "e7-rules-1"
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_SHORT_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*-?\s*([BM])\b")
_WORD_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s+(billion|million)\s+param", re.IGNORECASE)
_MODEL_CONTEXT = re.compile(r"param|model|llm", re.IGNORECASE)
BITS = (16, 8, 4)


@dataclass(frozen=True)
class Source:
    key: str
    text: str
    evidence_id: str | None = None   # a verified quote
    measured: bool = False           # a measured number (text is the value)


@dataclass(frozen=True)
class Item:
    id: str
    dimension: str
    label: str                       # FACT, CONCLUSION, HYPOTHESIS
    text: str
    source: str | None = None
    depends_on: tuple[str, ...] = ()
    proposed_label: str | None = None
    reason: str | None = None        # why the label was changed
    origin: str = "llm"              # llm or rule


def _numbers(text: str) -> set[str]:
    return {n.rstrip("0").rstrip(".") if "." in n else n for n in _NUMBER.findall(text)}


def validate(items: Sequence[Item], sources: Mapping[str, Source]) -> list[Item]:
    out: dict[str, Item] = {}
    for it in items:
        it = replace(it, proposed_label=it.proposed_label or it.label)
        if it.label != "FACT":
            out[it.id] = it
            continue
        if not it.source:
            out[it.id] = replace(it, label="HYPOTHESIS", reason="fact_without_source")
        elif it.source not in sources:
            out[it.id] = replace(it, label="HYPOTHESIS", reason="unknown_source")
        elif not _numbers(it.text) <= _numbers(sources[it.source].text):
            out[it.id] = replace(it, label="HYPOTHESIS", reason="number_not_in_source")
        else:
            out[it.id] = it
    accepted = {k for k, v in out.items() if v.label == "FACT"} | \
        {k for k, s in sources.items() if s.measured}
    for key, it in list(out.items()):
        if it.label != "CONCLUSION":
            continue
        if not it.depends_on:
            out[key] = replace(it, label="HYPOTHESIS", reason="conclusion_without_facts")
        elif not set(it.depends_on) <= accepted:
            out[key] = replace(it, label="HYPOTHESIS", reason="conclusion_on_unaccepted_fact")
    return [out[it.id] for it in items]


def parameter_count(text: str) -> float | None:
    """The one model size a quote states ("65B parameter model", "340 million parameters");
    None when it states none or several different sizes. "7B" counts only when a word like
    parameter or model follows within 20 characters ("5M examples" is not a size)."""
    found = {float(m.group(1)) * (1e9 if m.group(2).lower() == "billion" else 1e6)
             for m in _WORD_SIZE.finditer(text)}
    for m in _SHORT_SIZE.finditer(text):
        if _MODEL_CONTEXT.search(text[m.end():m.end() + 20]):
            found.add(float(m.group(1)) * (1e9 if m.group(2) == "B" else 1e6))
    return found.pop() if len(found) == 1 else None


def weight_memory_conclusions(items: Sequence[Item], sources: Mapping[str, Source], *,
                              vram_key: str) -> list[Item]:
    """CONCLUSION per accepted FACT whose quote states one model size: the memory of the
    weights alone at 16, 8 and 4 bits against the measured GPU memory."""
    vram = sources.get(vram_key)
    if vram is None or not vram.measured:
        return []
    try:
        vram_gb = float(vram.text)
    except ValueError:
        return []
    out = []
    for it in items:
        if it.label != "FACT" or not it.source or it.source not in sources:
            continue
        params = parameter_count(sources[it.source].text)
        if params is None:
            continue
        sizes = {b: params * b / 8 / 1e9 for b in BITS}
        fits = [f"{b}-bit" for b in BITS if sizes[b] <= vram_gb]
        size_text = ", ".join(f"{sizes[b]:.1f} GB at {b}-bit" for b in BITS)
        verdict = (f"they fit in it at {' and '.join(fits)} (weights only; activations, "
                   "optimizer state and context need more)") if fits else \
            "the weights alone do not fit at any of these precisions"
        out.append(Item(f"r-{it.id}", "compute", "CONCLUSION",
                        f"The weights alone of a {params / 1e9:g}B-parameter model take about "
                        f"{size_text}; the measured GPU has {vram_gb:.1f} GB, so {verdict}.",
                        None, (it.id, vram_key), "CONCLUSION", None, "rule"))
    return out


def dimension_ratings(items: Sequence[Item], dimensions: Sequence[str]
                      ) -> dict[str, tuple[str, str]]:
    """(rating, rationale) per dimension: SUPPORTED_BY_FACTS, HYPOTHESIS_ONLY or
    NOT_ASSESSED. A description of support, not a feasibility score."""
    out = {}
    for d in dimensions:
        mine = [i for i in items if i.dimension == d]
        n = {k: sum(1 for i in mine if i.label == k) for k in ("FACT", "CONCLUSION",
                                                               "HYPOTHESIS")}
        if n["FACT"] or n["CONCLUSION"]:
            rating = "SUPPORTED_BY_FACTS"
        elif n["HYPOTHESIS"]:
            rating = "HYPOTHESIS_ONLY"
        else:
            rating = "NOT_ASSESSED"
        out[d] = (rating, f"{n['FACT']} sourced fact(s), {n['CONCLUSION']} conclusion(s) from "
                          f"them, {n['HYPOTHESIS']} hypothesis(es) (labelled, not findings).")
    return out
