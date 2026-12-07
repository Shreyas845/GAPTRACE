"""E6 evaluation on the dev ideas (Addendum 6 C2, PLAN 6.2-6.3). Gold is read only here.

- Anticipation recall: ANTICIPATED dev ideas for which some claim names the known
  anticipating paper among its anticipating papers.
- Gap link: GAP_TARGETING ideas with a target row whose claim is aligned (DIRECT or
  ENABLING) with a run gap formed from the target row's source paper.
- False anticipation: GAP_TARGETING ideas with any claim labelled ANTICIPATED.
Counts are n/N with the HUMAN_VERIFIED count of the ideas; no significance is claimed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from contracts import BaseContract, GapObject, PaperRecord, PaperRole
from eval.gold_loaders import _human_verified, load_gap_rows, load_ideas


def paper_refs(p: PaperRecord) -> set[str]:
    """The paper as gold-style references ("arxiv:2305.14314", "doi:10...")."""
    refs = set()
    if p.arxiv_id:
        refs.add("arxiv:" + re.sub(r"v\d+$", "", p.arxiv_id.lower()))
    if p.doi:
        refs.add("doi:" + p.doi.lower())
    return refs


@dataclass
class E6IdeaResult:
    idea_id: str
    idea_type: str
    known_paper: str | None = None          # "arxiv:..." or "doi:..."
    target_row_id: str | None = None
    target_source: str | None = None
    human_verified: bool = False
    run_id: str | None = None
    failure: str | None = None
    labels: list[tuple[str, str]] = field(default_factory=list)       # (claim_id, label)
    named: list[str] = field(default_factory=list)                    # refs named by E6
    alignments: list[tuple[str, str]] = field(default_factory=list)   # (claim_id, alignment)
    aligned_sources: list[str] = field(default_factory=list)          # refs of aligned gaps
    known_in_snapshot: bool | None = None
    known_in_candidates: bool | None = None
    missing_papers: list[str] = field(default_factory=list)  # referenced, but no PaperRecord

    @property
    def anticipation_hit(self) -> bool:
        return self.known_paper is not None and self.known_paper in self.named

    @property
    def gap_link_hit(self) -> bool:
        return self.target_source is not None and self.target_source in self.aligned_sources

    @property
    def false_anticipation(self) -> bool:
        return self.idea_type == "GAP_TARGETING" and any(lbl == "ANTICIPATED"
                                                         for _c, lbl in self.labels)


def _frac(hits: Iterable[bool]) -> tuple[int, int]:
    values = list(hits)
    return sum(values), len(values)


def e6_metrics(results: Sequence[E6IdeaResult]) -> dict[str, tuple[int, int]]:
    """n/N per metric over completed ideas; failed runs are counted apart."""
    done = [r for r in results if r.failure is None]
    anticipated = [r for r in done if r.idea_type == "ANTICIPATED" and r.known_paper]
    targeting = [r for r in done if r.idea_type == "GAP_TARGETING"]
    return {
        "anticipation_recall": _frac(r.anticipation_hit for r in anticipated),
        "any_anticipation_label_on_anticipated": _frac(
            any(lbl in ("ANTICIPATED", "PARTIALLY_ANTICIPATED") for _c, lbl in r.labels)
            for r in anticipated),
        "known_paper_in_snapshot": _frac(bool(r.known_in_snapshot) for r in anticipated),
        "known_paper_in_candidates": _frac(bool(r.known_in_candidates) for r in anticipated),
        "gap_link": _frac(r.gap_link_hit for r in targeting if r.target_source),
        "false_anticipation": _frac(r.false_anticipation for r in targeting),
        "incomplete_runs": (sum(r.failure is not None for r in results), len(results)),
        "human_verified_ideas": (sum(r.human_verified for r in results), len(results)),
    }


def eval_ideas(directory: Path) -> list[E6IdeaResult]:
    """The dev ideas the E6 eval covers: ANTICIPATED ideas with a known anticipating paper
    and GAP_TARGETING ideas with a target row (whose source paper is the reference). Only
    the dev directory is read; never the sealed set."""
    sources = {r.row_id: str(r.source_paper) for r in load_gap_rows(directory).valid}
    out = []
    for idea in load_ideas(directory).valid:
        anticipated = idea.idea_type == "ANTICIPATED" and idea.anticipating_paper is not None
        targeting = idea.idea_type == "GAP_TARGETING" and bool(idea.target_row_id)
        if not (anticipated or targeting):  # other types (PARTIALLY_ANTICIPATED, D-184) are out
            continue
        out.append(E6IdeaResult(
            idea_id=idea.idea_id, idea_type=idea.idea_type,
            known_paper=str(idea.anticipating_paper) if idea.anticipating_paper else None,
            target_row_id=idea.target_row_id,
            target_source=sources.get(idea.target_row_id or ""),
            human_verified=_human_verified(idea.notes)))
    return out


def run_paper_ids(records: Sequence[BaseContract], details: Sequence[dict[str, Any]]
                  ) -> set[str]:
    """Every paper a run's E6 scoring refers to: COMPETITOR roles, gap sources and
    anticipating papers. Run folders do not store PaperRecords, so the caller loads these
    from the store (D-184)."""
    ids = {r.paper_id for r in records if isinstance(r, PaperRole)}
    ids |= {pid for r in records if isinstance(r, GapObject) for pid in r.source_paper_ids}
    ids |= {pid for d in details if d.get("engine") == "e6_align"
            for pid in d.get("anticipating_paper_ids", [])}
    return ids


def fill_from_run(result: E6IdeaResult, run_id: str, records: Sequence[BaseContract],
                  details: Sequence[dict[str, Any]]) -> None:
    """Copy one run's E6 labels, named papers and aligned gap sources into the result."""
    papers = {r.paper_id: r for r in records if isinstance(r, PaperRecord)}
    gaps = {r.gap_id: r for r in records if isinstance(r, GapObject)}
    competitors = {r.paper_id for r in records
                   if isinstance(r, PaperRole) and getattr(r.role, "value", r.role) == "COMPETITOR"}
    result.run_id = run_id
    result.missing_papers = sorted(run_paper_ids(records, details) - set(papers))
    for d in details:
        if d.get("engine") != "e6_align":
            continue
        if d.get("failure"):  # a claim without E6 features: the idea is incomplete, not a miss
            result.failure = result.failure or f"E6 extraction failed: {d['failure']}"[:200]
        result.labels.append((d["claim_id"], d["label"]))
        for pid in d.get("anticipating_paper_ids", []):
            if pid in papers:
                result.named.extend(sorted(paper_refs(papers[pid])))
        align = d["alignment"]
        result.alignments.append((d["claim_id"], align["label"]))
        if align["label"] in ("DIRECT", "ENABLING"):
            for gid in align["gap_ids"]:
                gap = gaps.get(gid)
                for pid in gap.source_paper_ids if gap else []:
                    if pid in papers:
                        result.aligned_sources.extend(sorted(paper_refs(papers[pid])))
    if result.known_paper:
        result.known_in_candidates = any(result.known_paper in paper_refs(papers[pid])
                                         for pid in competitors if pid in papers)
