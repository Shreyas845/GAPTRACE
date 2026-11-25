"""F2: E4 GAP_SOURCE evaluation on the dev gap rows (never data/gold/test).

For each row, E4 extracts gap candidates from the row's source paper in the snapshot of the
row's domain, once with the LLM and once with the regex baseline. A row is recovered when
some stored candidate covers at least RECOVERY_OVERLAP of the gold quote's tokens. Every
stored candidate quote is re-checked against the canonical text (must be 100%).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from contracts import Chunk, EvidenceRecord, PaperRecord
from core.llm import CallBudgetExhausted, LLMClient
from engines.common import EngineContext
from engines.e2_corpus.index import section_type
from engines.e2_corpus.retrieval import SnapshotRetriever
from engines.e4_evidence.quotes import locate_quote
from engines.e4_evidence.roles import (
    E4Stats,
    baseline_gap_candidates,
    extract_gap_candidates,
    select_gap_chunks,
)
from eval.gold_loaders import GapRow

RECOVERY_OVERLAP = 0.7
NEAR_MISS_OVERLAP = 0.4
_WORD = re.compile(r"[a-z0-9]+")
_HUMAN = re.compile(r"HUMAN_VERIFIED:\s*(YES|NO)\b")


def token_overlap(gold: str, candidate: str) -> float:
    """Share of the gold quote's distinct word tokens that appear in the candidate."""
    g = set(_WORD.findall(gold.lower()))
    c = set(_WORD.findall(candidate.lower()))
    return len(g & c) / len(g) if g else 0.0


def human_verified(note: str) -> bool:
    """True only when the first HUMAN_VERIFIED marker in the note says YES."""
    match = _HUMAN.search(note or "")
    return bool(match and match.group(1) == "YES")


@dataclass
class MethodResult:
    candidates: list[EvidenceRecord] = field(default_factory=list)
    stats: E4Stats = field(default_factory=E4Stats)
    best_overlap: float = 0.0
    best_quote: str | None = None
    audited: int = 0
    audited_ok: int = 0
    error: str | None = None

    @property
    def recovered(self) -> bool:
        return self.best_overlap >= RECOVERY_OVERLAP

    @property
    def near_miss(self) -> bool:
        return NEAR_MISS_OVERLAP <= self.best_overlap < RECOVERY_OVERLAP


@dataclass
class RowEval:
    row_id: str
    domain: str
    source: str
    status: str  # evaluated | source_not_in_snapshot | no_snapshot | no_chunks
    human_verified: bool
    gold_in_canonical: bool | None = None
    gold_in_selected_chunks: bool | None = None
    abstract_only: bool | None = None
    llm: MethodResult | None = None
    regex: MethodResult | None = None


def _score(result: MethodResult, gold: str, text_of: Callable[[str], str | None],
           doc_of: dict[str, str]) -> None:
    for record in result.candidates:
        overlap = token_overlap(gold, record.quote)
        if overlap > result.best_overlap:
            result.best_overlap, result.best_quote = overlap, record.quote
        canonical = text_of(doc_of[record.chunk_id]) if record.chunk_id in doc_of else None
        result.audited += 1
        result.audited_ok += int(canonical is not None
                                 and canonical[record.char_start:record.char_end] == record.quote)


def evaluate_row(ctx: EngineContext, row: GapRow, paper: PaperRecord, chunks: Sequence[Chunk],
                 text_of: Callable[[str], str | None], llm: LLMClient | None, *,
                 max_chunks: int, max_items: int) -> RowEval:
    out = RowEval(row.row_id, row.domain, str(row.source_paper), "evaluated",
                  human_verified(row.search_notes))
    if not chunks:
        out.status = "no_chunks"
        return out
    doc_of = {c.chunk_id: c.document_id for c in chunks}
    out.gold_in_canonical = any(locate_quote(text_of(d) or "", row.gap_quote) is not None
                                for d in dict.fromkeys(doc_of.values()))
    selected = select_gap_chunks(chunks, max_chunks)
    out.gold_in_selected_chunks = any(locate_quote(c.text, row.gap_quote) is not None
                                      or token_overlap(row.gap_quote, c.text) >= RECOVERY_OVERLAP
                                      for c in selected)
    out.abstract_only = all(section_type(c.section) == "abstract" for c in chunks)
    regex = MethodResult()
    regex.candidates, regex.stats = baseline_gap_candidates(
        ctx, paper, chunks, text_of, max_chunks=max_chunks, abstract_only=out.abstract_only)
    _score(regex, row.gap_quote, text_of, doc_of)
    out.regex = regex
    if llm is not None:
        result = MethodResult()
        try:
            result.candidates, result.stats = extract_gap_candidates(
                ctx, paper, chunks, text_of, llm, max_chunks=max_chunks, max_items=max_items,
                abstract_only=out.abstract_only)
        except CallBudgetExhausted as exc:
            result.error = str(exc)
        _score(result, row.gap_quote, text_of, doc_of)
        out.llm = result
    return out


def evaluate_rows(rows: Sequence[GapRow], *, retrievers: dict[str, SnapshotRetriever],
                  resolve: Callable[[str, GapRow], str | None],
                  make_ctx: Callable[[], EngineContext], llm: LLMClient | None,
                  max_chunks: int, max_items: int) -> list[RowEval]:
    out = []
    for row in rows:
        retriever = retrievers.get(row.domain)
        hv = human_verified(row.search_notes)
        if retriever is None:
            out.append(RowEval(row.row_id, row.domain, str(row.source_paper), "no_snapshot", hv))
            continue
        pid = resolve(retriever.snapshot_id, row)
        if pid is None:
            out.append(RowEval(row.row_id, row.domain, str(row.source_paper),
                               "source_not_in_snapshot", hv))
            continue
        paper = retriever.paper(pid)
        chunks = retriever.paper_chunks(pid)
        out.append(evaluate_row(make_ctx(), row, paper, chunks, retriever.canonical_text, llm,
                                max_chunks=max_chunks, max_items=max_items))
    return out


def summarize(results: Sequence[RowEval]) -> dict[str, Any]:
    done = [r for r in results if r.status == "evaluated"]

    def method(name: str) -> dict[str, Any]:
        res = [getattr(r, name) for r in done if getattr(r, name) is not None]
        stored = sum(len(m.candidates) for m in res)
        proposed = sum(m.stats.proposed for m in res)
        dropped = sum(m.stats.dropped_unverified for m in res)
        audited = sum(m.audited for m in res)
        ok = sum(m.audited_ok for m in res)
        return {"rows": len(res), "recovered": sum(m.recovered for m in res),
                "near_misses": sum(m.near_miss for m in res),
                "candidates_per_paper": round(stored / len(res), 2) if res else None,
                "proposed": proposed, "dropped_unverified": dropped,
                "drop_rate": round(dropped / proposed, 4) if proposed else 0.0,
                "verification": f"{ok}/{audited}",
                "verification_rate": ok / audited if audited else 1.0,
                "llm_calls": sum(m.stats.llm_calls for m in res),
                "llm_failures": sum(m.stats.llm_failures for m in res)}

    return {"rows": len(results), "evaluated": len(done),
            "human_verified_rows": sum(r.human_verified for r in results),
            "status_counts": {s: sum(r.status == s for r in results)
                              for s in sorted({r.status for r in results})},
            "llm": method("llm"), "regex_baseline": method("regex")}
