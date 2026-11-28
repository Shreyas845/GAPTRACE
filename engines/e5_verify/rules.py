"""The only place that assigns condition states and gap statuses (Addendum 5 V1).

Inputs are features (NLI scores, the E4 closure extraction, a second opinion, coverage
counts); outputs are states, statuses and reason codes. Everything here is deterministic
and versioned; thresholds come from `core.config.e5.E5Thresholds` and their hash is stored
with every verdict. No evidence never means OPEN (UNMET needs adequate coverage), a high NLI
score never means CLOSED (MET needs a verified DEMONSTRATED extraction and a second opinion),
and contradicting evidence is kept but never flips a state.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from core.config.e5 import E5Thresholds

RULES_VERSION = "e5-rules-3"  # rules-2 + caption cap, quote-premise NLI (Addendum 6 Part 0)
STRENGTH_ORDER = {"DEMONSTRATED": 3, "CLAIMED": 2, "PROPOSED": 1}
COVERAGE_PREFIX = "coverage_"


@dataclass(frozen=True)
class EvidenceFeatures:
    """Features of one (condition, passage) pair (V2)."""

    chunk_id: str
    paper_id: str
    evidence_id: str | None       # the verified closure extraction, if any
    entailment: float
    contradiction: float
    neutral: float
    strength: str | None           # DEMONSTRATED / CLAIMED / PROPOSED from the extraction
    quote_verified: bool
    describes_source: bool
    scope_match: bool
    abstract_only: bool
    rerank: float
    available_date: date | None
    cites_source: bool             # a feature only, never a status
    second_opinion: str | None     # "full" / "partial" / "none"; None when not asked
    samples_agree: bool = True     # full profile: a majority among the samples exists
    caption: bool = False          # the quote (or its sentence) is a table or figure caption
    premise: str = "chunk"         # NLI premise: "quote" (in its sentence) or "chunk"


@dataclass(frozen=True)
class CoverageRecord:
    full_text_papers: int
    passages_per_condition: dict[str, int]
    sources_used: int
    affecting_skips: list[str]


@dataclass(frozen=True)
class CoverageVerdict:
    adequate: bool
    reasons: list[str]


@dataclass
class ConditionResult:
    condition_id: str
    state: str
    adequacy: str
    evidence_strength: str
    support_ids: list[str]
    counter_ids: list[str]
    contradicting: list[dict[str, Any]]
    nli_scores: dict[str, float]
    reason_codes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class GapResult:
    status: str
    invalid_at_source: bool
    reason_codes: list[str]


def thresholds_hash(t: E5Thresholds) -> str:
    return hashlib.sha256(json.dumps(t.model_dump(), sort_keys=True).encode()).hexdigest()


_CAPTION = re.compile(r"^\s*(?:table|tab\.|figure|fig\.)\s*(?:\d+|[ivxlc]+)\s*[:.\-–—]",
                      re.IGNORECASE)


def is_caption(text: str) -> bool:
    """A table or figure caption ("Table 1: ...", "Fig. 2. ..."). Deterministic feature."""
    return bool(_CAPTION.match(text))


def effective_strength(f: EvidenceFeatures) -> str | None:
    """V2: abstract-only evidence is capped at CLAIMED; so is a caption (Addendum 6 0.3): a
    caption names what a table shows, not the result itself."""
    if f.strength == "DEMONSTRATED" and (f.abstract_only or f.caption):
        return "CLAIMED"
    return f.strength


def _extracted(f: EvidenceFeatures) -> bool:
    return f.strength is not None and f.evidence_id is not None and f.quote_verified


def needs_second_opinion(f: EvidenceFeatures, t: E5Thresholds) -> bool:
    """V9 fast: ask only when the evidence would yield MET or PARTLY_MET with agreement."""
    return (_extracted(f) and not f.describes_source and f.samples_agree
            and f.entailment >= t.partly_entailment)


def coverage_adequacy(c: CoverageRecord, t: E5Thresholds) -> CoverageVerdict:
    reasons = []
    if c.full_text_papers < t.min_full_text_papers:
        reasons.append(f"{COVERAGE_PREFIX}full_text_papers:{c.full_text_papers}"
                       f"<{t.min_full_text_papers}")
    for cid, n in sorted(c.passages_per_condition.items()):
        if n < t.min_passages_per_condition:
            reasons.append(f"{COVERAGE_PREFIX}passages:{cid}:{n}"
                           f"<{t.min_passages_per_condition}")
    if c.sources_used < t.min_discovery_sources:
        reasons.append(f"{COVERAGE_PREFIX}sources:{c.sources_used}<{t.min_discovery_sources}")
    reasons += [f"{COVERAGE_PREFIX}skip:{s}" for s in c.affecting_skips]
    return CoverageVerdict(not reasons, reasons)


def condition_state(condition_id: str, features: Sequence[EvidenceFeatures],
                    coverage: CoverageVerdict, t: E5Thresholds, *, use_nli: bool = True,
                    exclude_self: bool = True, use_second_opinion: bool = True,
                    extraction_failed: bool = False) -> ConditionResult:
    """V3 for one condition. The keyword switches exist only for the B5 ablations."""

    def entail_at_least(f: EvidenceFeatures, threshold: float) -> bool:
        return not use_nli or f.entailment >= threshold

    def opinion(f: EvidenceFeatures) -> str | None:
        return f.second_opinion if use_second_opinion else "full"

    def self_ok(f: EvidenceFeatures) -> bool:
        return not (exclude_self and f.describes_source)

    supporting = [f for f in features if _extracted(f) and self_ok(f)]
    met = [f for f in supporting if effective_strength(f) == "DEMONSTRATED" and f.scope_match
           and entail_at_least(f, t.met_entailment) and opinion(f) == "full"
           and f.samples_agree]
    partly = [f for f in supporting if entail_at_least(f, t.partly_entailment)
              and opinion(f) in ("full", "partial") and f.samples_agree]
    nli_only = [f for f in features if not _extracted(f) and use_nli
                and f.entailment >= t.partly_entailment]
    self_only = [f for f in features if _extracted(f) and not self_ok(f)]

    reasons: list[str] = []
    if met:
        state, accepted = "MET", met
    elif partly:
        state, accepted = "PARTLY_MET", partly
        best = max(partly, key=lambda f: (STRENGTH_ORDER.get(effective_strength(f) or "", 0),
                                          f.entailment))
        reasons += _met_blockers(best, t, use_nli, opinion(best))
    else:
        accepted = []
        if supporting:
            state = "UNDETERMINED"
            for f in supporting:
                if use_nli and f.entailment < t.partly_entailment:
                    reasons.append("entailment_below_partly")
                    continue  # no second opinion is due below the entailment gate
                if opinion(f) == "none":
                    reasons.append("second_opinion_disagreement")
                elif opinion(f) is None:
                    reasons.append("second_opinion_missing")
                if not f.samples_agree:
                    reasons.append("samples_disagree")
        elif extraction_failed:  # no extraction happened: absence of evidence is unknown
            state = "UNDETERMINED"
            reasons.append("extraction_failed")
        elif nli_only:
            state = "UNDETERMINED"
            reasons.append("nli_only_no_extracted_evidence")
        elif self_only:
            state = "UNDETERMINED"
            reasons.append("only_self_describing_evidence")
        elif coverage.adequate:
            state = "UNMET"
            reasons.append("no_supporting_evidence")
        else:
            state = "UNDETERMINED"
            reasons += ["no_supporting_evidence", *coverage.reasons]

    contradicting = [{"chunk_id": f.chunk_id, "paper_id": f.paper_id,
                      "evidence_id": f.evidence_id, "contradiction": round(f.contradiction, 4),
                      "stance": "contradicts"}
                     for f in features if f.contradiction >= t.contradiction]
    strengths = [s for f in supporting if (s := effective_strength(f))]
    if strengths:
        strength = max(strengths, key=lambda s: STRENGTH_ORDER[s])
    else:
        strength = "PROPOSED"
        reasons.append("strength_not_applicable")
    if state == "MET":
        adequacy = "STRONG"
    elif state == "PARTLY_MET":
        adequacy = "MODERATE"
    elif supporting or nli_only:
        adequacy = "WEAK"
    else:
        adequacy = "INSUFFICIENT"
    return ConditionResult(
        condition_id=condition_id, state=state, adequacy=adequacy,
        evidence_strength=strength,
        support_ids=[f.evidence_id for f in accepted if f.evidence_id],
        counter_ids=[f.chunk_id for f in features if f.contradiction >= t.contradiction],
        contradicting=contradicting,
        nli_scores={f.chunk_id: round(f.entailment, 4) for f in features},
        reason_codes=list(dict.fromkeys(reasons)))


def _met_blockers(f: EvidenceFeatures, t: E5Thresholds, use_nli: bool,
                  opinion: str | None) -> list[str]:
    out = []
    strength = effective_strength(f)
    if strength != "DEMONSTRATED":
        out.append(f"strength_{(strength or 'none').lower()}"
                   + ("_abstract_only" if f.abstract_only else "")
                   + ("_caption" if f.caption and f.strength == "DEMONSTRATED" else ""))
    if not f.scope_match:
        out.append("scope_mismatch")
    if use_nli and f.entailment < t.met_entailment:
        out.append("entailment_below_met")
    if opinion == "partial":
        out.append("second_opinion_partial")
    return out


def gap_status(states: Sequence[str], *, invalid_at_source: bool = False,
               conditions_formed: bool = True) -> GapResult:
    """V5."""
    if invalid_at_source:
        return GapResult("UNDETERMINED", True, ["source_quote_not_found"])
    if not conditions_formed:
        return GapResult("UNDETERMINED", False, ["conditions_not_formed"])
    if not states:
        return GapResult("UNDETERMINED", False, ["no_conditions"])
    if all(s == "MET" for s in states):
        return GapResult("CLOSED", False, ["all_conditions_met"])
    if any(s in ("MET", "PARTLY_MET") for s in states):
        return GapResult("PARTIALLY_ADDRESSED", False, ["some_conditions_met_or_partly"])
    if all(s == "UNMET" for s in states):
        return GapResult("OPEN", False, ["all_conditions_unmet_with_adequate_coverage"])
    return GapResult("UNDETERMINED", False, ["conditions_undetermined"])


def only_coverage_blocked(states: Sequence[tuple[str, Sequence[str]]]) -> bool:
    """V8: retry only when every UNDETERMINED condition is blocked by coverage alone."""
    undetermined = [r for s, r in states if s == "UNDETERMINED"]
    if not undetermined:
        return False
    return all(any(x.startswith(COVERAGE_PREFIX) for x in r)
               and all(x.startswith(COVERAGE_PREFIX) or x in ("no_supporting_evidence",
                                                               "strength_not_applicable")
                       for x in r) for r in undetermined)


def majority(samples: Sequence[str | None]) -> tuple[str | None, bool]:
    """V9 full profile: the majority value of the samples, or (None, False) without one."""
    if not samples:
        return None, False
    value, count = Counter(samples).most_common(1)[0]
    if count * 2 > len(samples):
        return value, True
    return None, False


def b1_status(scores: Sequence[tuple[float, bool]], t: E5Thresholds) -> tuple[str, float]:
    """Baseline B1 (the prototype rule, rebuilt from the spec): the highest entailment over
    the passages, times 0.8 when the paper's date is suspect."""
    if not scores:
        return "UNDETERMINED", 0.0
    s = round(max(e * (t.b1_suspect_factor if suspect else 1.0) for e, suspect in scores), 4)
    if s >= t.b1_closed:
        return "CLOSED", s
    if s >= t.b1_partial:
        return "PARTIALLY_ADDRESSED", s
    return "UNDETERMINED", s
