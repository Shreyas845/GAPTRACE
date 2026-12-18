"""Gap specificity filter for the idea-mode path (docs/DOMAIN_EXPANSION_LOG.md, Phase 4c).

A gap candidate is kept only when its quote names a limitation and enough specific content (a
method, task, dataset or setting). Generic survey sentences ("more research is needed in this
area") are rejected with a logged reason. Rules only: word lists and counts, no model, and no
gold row was used to write or tune them. It runs on typed-idea runs only, so the dev-idea and
evaluation paths are unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

VERSION = "gap-specificity/0.2"
MIN_SPECIFIC_TERMS = 3          # specific content words needed
MIN_SPECIFIC_WITH_MARKER = 2    # ... or this many plus one technical marker

LIMITATION = re.compile(
    r"\b(lack\w*|limit\w*|fail\w*|challeng\w*|difficult\w*|remain\w*|unexplored|"
    r"under-?explored|under-?studied|unclear|unknown|unsolved|unresolved|open (?:problem|"
    r"question|issue|challenge)s?|not (?:yet|been|well|fully|always|clear)|insufficient\w*|"
    r"cannot|can't|unable|inability|struggl\w*|bottleneck\w*|drawback\w*|shortcoming\w*|"
    r"gaps?|need(?:s|ed)? (?:to|for)|future (?:work|research)|however|poor\w*|degrad\w*|"
    r"costly|expensive|scarc\w*|rarely|few|little|neglect\w*|overlook\w*|ignor\w*|"
    r"restrict\w*|constrain\w*|vulnerab\w*|prone|sensitiv\w*|bias\w*|inaccura\w*|"
    r"unreliab\w*|hinder\w*|impractical|infeasible|lower|worse|weak\w*|only)\b", re.I)

# Words that carry no specific content in a gap sentence.
GENERIC = frozenset("""
a about above across after again against all also although among an and another any approach
approaches are area areas as aspect aspects at based be been being both but by can could current
currently data develop developed developing development different direction directions do does
domain domains each effective efficient either even existing explore explored exploring field
fields for from further future have help however how important improve improved improvement
improvements in including into investigate investigated investigation is issue issues it its
literature many may method methods might model models more most much need needed needs new
not novel of often on one or other our over paper papers performance potential problem problems
promising propose proposed provide recent recently remain remains research researchers review
should several significant so solution solutions some still studies study such survey system
systems task tasks technique techniques than that the their them there these they this those
through thus to toward towards under understanding use used using various very was way ways we
well were what when where whether which while who will with within without work works would yet
challenge challenges challenging limitation limitations limited lack lacking gap gaps open
""".split())

# 0.2: open-ended future-work templates. A sentence matching one is a gap only when it also
# names something concrete (a technical marker such as a dataset or model name). Written from
# sentences seen in the 17-18 Dec smoke runs across domains, not from gold rows.
GENERIC_FUTURE = re.compile(
    r"\b(?:several|many|other|different|possible|potential)\s+(?:potential\s+|possible\s+)?"
    r"(?:variations?|variants?|extensions?|modifications?|improvements?)\b"
    r"|\bmore\s+(?:\w+\s+){0,3}(?:data|datasets?|samples|images)\s+(?:\w+\s+){0,2}"
    r"(?:needed|required|necessary)\b"
    r"|\b(?:further|more|additional)\s+(?:investigation|research|studies|study|work|"
    r"experiments?)\s+(?:is|are|will be)\s+(?:needed|required|necessary)\b", re.I)

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9\-]+")
_MARKER = re.compile(r"(?<![A-Za-z])(?:[A-Z]{2,}[A-Za-z0-9]*|[A-Za-z]+[0-9]+[A-Za-z0-9]*|"
                     r"[a-z]+[A-Z][A-Za-z]+|[A-Za-z]+-[A-Za-z]+)")


@dataclass(frozen=True)
class SpecificityCheck:
    kept: bool
    reason: str               # "" when kept
    specific_terms: tuple[str, ...]
    markers: tuple[str, ...]


def check(text: str) -> SpecificityCheck:
    words = [w for w in _WORD.findall(text)]
    specific = tuple(dict.fromkeys(w.lower() for w in words
                                   if w.lower() not in GENERIC and len(w) > 2
                                   and not LIMITATION.fullmatch(w)))
    markers = tuple(dict.fromkeys(_MARKER.findall(text)))
    if not LIMITATION.search(text) and not GENERIC_FUTURE.search(text):
        return SpecificityCheck(False, "no limitation stated", specific, markers)
    if (m := GENERIC_FUTURE.search(text)) and not markers:
        return SpecificityCheck(False, f"open-ended future work: {m.group(0)!r}", specific,
                                markers)
    if len(specific) >= MIN_SPECIFIC_TERMS or (
            markers and len(specific) >= MIN_SPECIFIC_WITH_MARKER):
        return SpecificityCheck(True, "", specific, markers)
    return SpecificityCheck(False, f"too generic: {len(specific)} specific term(s)"
                            + (f" {list(specific)}" if specific else ""), specific, markers)


def filter_texts(items: Sequence[tuple[str, str]]) -> tuple[set[str], list[dict[str, str]]]:
    """(ids kept, rejected [{id, reason, text}]) for (id, text) pairs."""
    kept: set[str] = set()
    rejected: list[dict[str, str]] = []
    for item_id, text in items:
        result = check(text)
        if result.kept:
            kept.add(item_id)
        else:
            rejected.append({"id": item_id, "reason": result.reason, "text": text[:300]})
    return kept, rejected


__all__ = ["VERSION", "SpecificityCheck", "check", "filter_texts"]
