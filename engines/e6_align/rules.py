"""E6 rules (Addendum 6 B1, D-163): the only code that assigns anticipation, gap alignment
and gap outcome labels. Inputs are features (LLM overlap, facets and strength; quote
verification; available dates); thresholds come from config (E6Thresholds).

Labels: ANTICIPATED, PARTIALLY_ANTICIPATED, NONE_FOUND_IN_SCOPE, UNDETERMINED. Similarity
never establishes anything (CLAUDE.md 2.1 rule 4) and no label means "novel": the absence
of evidence is NONE_FOUND_IN_SCOPE only with adequate coverage, else UNDETERMINED.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

from core.config.e6 import E6Thresholds

RULES_VERSION = "e6-rules-2"  # NLI gate, second opinion, caption cap (D-183)
ANTICIPATING_STRENGTHS = frozenset({"DEMONSTRATED", "CLAIMED"})


@dataclass(frozen=True)
class AnticipationFeature:
    paper_id: str
    evidence_id: str | None
    quote_verified: bool
    overlap: str                      # "full", "partial" or "none" (LLM feature)
    strength: str | None              # DEMONSTRATED, CLAIMED, PROPOSED (LLM feature)
    facets_covered: tuple[str, ...]   # claim facets the passage covers (LLM feature)
    available_date: date | None
    entailment: float | None          # NLI of the quote sentence against the claim
    abstract_only: bool
    second_opinion: str | None = None # "full" / "partial" / "none"; None when not obtained
    caption: bool = False             # the quote (or its sentence) is a table/figure caption


@dataclass(frozen=True)
class E6Coverage:
    candidate_papers: int             # dated candidates on or before the as_of
    full_text_papers: int
    excluded_undated: int
    excluded_after_as_of: int
    extraction_failed: bool


@dataclass(frozen=True)
class AnticipationResult:
    label: str
    paper_ids: list[str]
    evidence_ids: list[str]
    reason_codes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class GapLink:
    gap_id: str
    relation: str                     # "direct", "enabling" or "none" (LLM feature)
    condition_ids: tuple[str, ...]


@dataclass(frozen=True)
class AlignmentResult:
    alignment: str                    # DIRECT, ENABLING, NONE_FOUND
    gap_ids: list[str]
    condition_ids: list[str]
    outcome: str                      # GROUNDED, TARGETS_ADDRESSED_PROBLEM, UNANCHORED
    reason_codes: list[str] = field(default_factory=list)


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def _covered(feature: AnticipationFeature, facets: Collection[str]) -> set[str]:
    wanted = {_norm(f) for f in facets}
    return {_norm(f) for f in feature.facets_covered} & wanted


def effective_strength(f: AnticipationFeature) -> str | None:
    """As E5 (V2, Addendum 6 0.3): abstract-only or caption evidence is capped at CLAIMED."""
    if f.strength == "DEMONSTRATED" and (f.abstract_only or f.caption):
        return "CLAIMED"
    return f.strength


def guard_reasons(f: AnticipationFeature, t: E6Thresholds) -> list[str]:
    """Why a full, all-facet feature may not anticipate (e6-rules-2); empty when it may."""
    out = []
    if f.entailment is None or f.entailment < t.anticipated_entailment:
        out.append("entailment_below_anticipated")
    if f.second_opinion is None:
        out.append("second_opinion_missing")
    elif f.second_opinion != "full":
        out.append("second_opinion_disagreement")
    return out


def needs_second_opinion(f: AnticipationFeature, claim_facets: Sequence[str],
                         t: E6Thresholds) -> bool:
    """Only a candidate that passes every other ANTICIPATED test is worth a second call."""
    wanted = {_norm(x) for x in claim_facets}
    return (f.quote_verified and f.evidence_id is not None and f.overlap == "full"
            and effective_strength(f) in ANTICIPATING_STRENGTHS
            and _covered(f, claim_facets) >= wanted
            and f.entailment is not None and f.entailment >= t.anticipated_entailment)


def anticipation(features: Sequence[AnticipationFeature], claim_facets: Sequence[str],
                 coverage: E6Coverage, as_of: date, t: E6Thresholds) -> AnticipationResult:
    reasons: list[str] = []
    usable: list[AnticipationFeature] = []
    for f in features:
        if not f.quote_verified or f.evidence_id is None:
            continue
        if f.available_date is None:
            reasons.append("excluded_undated")
            continue
        if f.available_date > as_of:  # leakage rule: never a paper from after the as_of
            reasons.append("excluded_after_as_of")
            continue
        if f.overlap in ("full", "partial"):
            usable.append(f)
    wanted = {_norm(x) for x in claim_facets}

    candidates = [f for f in usable if f.overlap == "full"
                  and effective_strength(f) in ANTICIPATING_STRENGTHS
                  and _covered(f, claim_facets) >= wanted]
    full = [f for f in candidates if not guard_reasons(f, t)]
    if full:
        return _result("ANTICIPATED", full, reasons)
    for f in candidates:  # e6-rules-2: blocked candidates fall to PARTIALLY_ANTICIPATED
        reasons.extend(guard_reasons(f, t))

    partial = [f for f in usable if _covered(f, claim_facets) or not wanted]
    if partial:
        if any(f.overlap == "full" and effective_strength(f) not in ANTICIPATING_STRENGTHS
               for f in partial):
            reasons.append("strength_proposed")
        if any(f.overlap == "full" and _covered(f, claim_facets) < wanted for f in partial):
            reasons.append("facets_missing")
        if any(f.overlap == "partial" for f in partial):
            reasons.append("overlap_partial")
        return _result("PARTIALLY_ANTICIPATED", partial, reasons)

    if coverage.extraction_failed:
        return AnticipationResult("UNDETERMINED", [], [], _dedup([*reasons, "extraction_failed"]))
    thin = []
    if coverage.candidate_papers < t.min_candidate_papers:
        thin.append("coverage_candidates")
    if coverage.full_text_papers < t.min_full_text_papers:
        thin.append("coverage_full_text")
    if thin:
        return AnticipationResult("UNDETERMINED", [], [], _dedup([*reasons, *thin]))
    return AnticipationResult("NONE_FOUND_IN_SCOPE", [], [],
                              _dedup([*reasons, "no_qualifying_quote"]))


def _result(label: str, chosen: Sequence[AnticipationFeature],
            reasons: list[str]) -> AnticipationResult:
    papers = list(dict.fromkeys(f.paper_id for f in chosen))
    evidence = list(dict.fromkeys(f.evidence_id for f in chosen if f.evidence_id))
    return AnticipationResult(label, papers, evidence, _dedup(reasons))


def _dedup(codes: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(codes))


def gap_alignment(links: Sequence[GapLink], frozen_by_gap: Mapping[str, Collection[str]],
                  statuses: Mapping[str, str | None]) -> AlignmentResult:
    """DIRECT: the claim would meet a frozen closure condition of a verified gap; ENABLING:
    it supplies a prerequisite; outcome from the aligned gaps' latest E5 status."""
    reasons: list[str] = []
    direct: dict[str, list[str]] = {}
    enabling: list[str] = []
    for link in links:
        if link.relation == "none":
            continue
        if link.gap_id not in frozen_by_gap:
            reasons.append("unknown_gap")
            continue
        if link.relation == "direct":
            named = [c for c in link.condition_ids if c in frozen_by_gap[link.gap_id]]
            if named:
                direct.setdefault(link.gap_id, [])
                direct[link.gap_id] += [c for c in named if c not in direct[link.gap_id]]
            else:
                reasons.append("direct_without_condition")
        elif link.relation == "enabling":
            enabling.append(link.gap_id)
    if direct:
        alignment, gap_ids = "DIRECT", list(direct)
        condition_ids = [c for cs in direct.values() for c in cs]
    elif enabling:
        alignment, gap_ids, condition_ids = "ENABLING", list(dict.fromkeys(enabling)), []
    else:
        return AlignmentResult("NONE_FOUND", [], [], "UNANCHORED",
                               _dedup([*reasons, "no_aligned_gap"]))
    found = [statuses.get(g) for g in gap_ids]
    if any(s in ("OPEN", "PARTIALLY_ADDRESSED") for s in found):
        outcome = "GROUNDED"
    elif "CLOSED" in found:
        outcome = "TARGETS_ADDRESSED_PROBLEM"
    else:
        outcome = "UNANCHORED"
        if "UNDETERMINED" in found:
            reasons.append("aligned_gap_undetermined")
        if None in found:
            reasons.append("aligned_gap_incomplete")
    return AlignmentResult(alignment, gap_ids, condition_ids, outcome, _dedup(reasons))
