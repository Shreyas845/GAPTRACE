"""E4 role-conditioned evidence extraction (Addendum 3 Part D). E4 only proposes (C8).

GAP_SOURCE: chunks chosen by section (limitations, future work, discussion, conclusion)
and by cue phrases; the LLM proposes gap candidates. COMPETITOR: what a paper demonstrates
about each idea claim. CLOSURE_CANDIDATE: passages that may address a condition, flagged
when they describe the source paper's own work. Every quote must be found in the paper's
canonical text (C3) and is stored as the exact canonical substring with its offsets; a quote
that cannot be found is dropped and counted. An LLM answer that fails validation twice is
dropped and counted (C2). EvidenceRecord has no strength or flag fields (proposed in
docs/CONTRACT_PROPOSALS.md), so they are written to `rationale` as key=value pairs.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from contracts import Chunk, EvidenceRecord, PaperRecord
from contracts.enums import EvidenceType
from contracts.ids import evidence_id
from core.llm import (
    CallBudgetExhausted,
    LLMClient,
    LLMValidationError,
    NoProviderAvailable,
    Prompt,
    load_prompt,
)
from engines.common import EngineContext
from engines.e2_corpus.index import section_type
from engines.e4_evidence.quotes import MATCHER_VERSION, locate_quote_match

ENGINE = "e4_evidence"
VERSION = "0.3.0"
GAP_SECTION_TYPES = frozenset({"limitations", "future_work", "discussion", "conclusion"})
GAP_CUES = re.compile(
    r"\b(we leave|future work|future research|future directions?|limitations?|not evaluated|"
    r"did not|do not (?:address|consider|evaluate)|remains? (?:open|unclear|unexplored|"
    r"unsolved|an open|untested)|untested|not (?:tested|measured|studied)|"
    r"beyond the scope|open (?:question|problem)|left for)\b", re.I)
LONG_PROMPT_CHARS = 20_000  # about 5k tokens: route to the long-public-text provider
# Private prompts cannot fall back to the long-context public provider (C4), so they are
# split to fit the smallest per-minute token limit among the private-capable providers
# (Groq free tier: 8k tokens per minute, prompt plus answer). About 3k tokens of passages.
PRIVATE_BATCH_CHARS = 12_000
REGEX_EXTRACTOR = "e4-regex/v1"
_SENTENCE = re.compile(r"[^\s][^.!?]*[.!?]")

TextOf = Callable[[str], str | None]


class GapItem(BaseModel):
    passage_id: str
    quote: str = Field(min_length=10)
    gap_type: Literal["EXPLICIT", "IMPLICIT"]
    restatement: str
    confidence: float = Field(ge=0.0, le=1.0)


class GapItems(BaseModel):
    items: list[GapItem] = Field(default_factory=list, max_length=20)


class CompetitorItem(BaseModel):
    claim_id: str
    passage_id: str
    quote: str = Field(min_length=10)
    evidence_type: Literal["CONTRIBUTION", "METHOD", "RESULT"]
    strength: Literal["DEMONSTRATED", "CLAIMED", "PROPOSED"]
    confidence: float = Field(ge=0.0, le=1.0)


class CompetitorItems(BaseModel):
    items: list[CompetitorItem] = Field(default_factory=list, max_length=30)


class ClosureItem(BaseModel):
    passage_id: str
    quote: str = Field(min_length=10)
    strength: Literal["DEMONSTRATED", "CLAIMED", "PROPOSED"]
    describes_source_paper: bool
    confidence: float = Field(ge=0.0, le=1.0)


class ClosureItems(BaseModel):
    items: list[ClosureItem] = Field(default_factory=list, max_length=20)


@dataclass
class E4Stats:
    papers: int = 0
    llm_calls: int = 0
    llm_failures: int = 0
    proposed: int = 0
    verified: int = 0
    dropped_unverified: int = 0
    stored: int = 0
    audited_ok: int = 0
    failure_reasons: list[str] = field(default_factory=list)
    case_folded_ids: list[str] = field(default_factory=list)  # matched with case folded

    @property
    def verification_rate(self) -> float:
        """Share of stored quotes that equal canonical_text[start:end] (must be 1.0)."""
        return self.audited_ok / self.stored if self.stored else 1.0

    @property
    def drop_rate(self) -> float:
        return self.dropped_unverified / self.proposed if self.proposed else 0.0

    def add(self, other: E4Stats) -> None:
        for name in ("papers", "llm_calls", "llm_failures", "proposed", "verified",
                     "dropped_unverified", "stored", "audited_ok"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.failure_reasons += other.failure_reasons
        self.case_folded_ids += other.case_folded_ids


def select_gap_chunks(chunks: Sequence[Chunk], max_chunks: int) -> list[Chunk]:
    """Tiers, each in document order: a gap section with a cue, a cue anywhere else, then a
    gap section without a cue. Explicit cue text outranks a section label, so long uncued
    conclusion sections cannot crowd out stated gaps under the cap (D-109)."""
    def tier(c: Chunk) -> int | None:
        in_section = section_type(c.section) in GAP_SECTION_TYPES
        cue = GAP_CUES.search(c.text) is not None
        if in_section and cue:
            return 0
        if cue:
            return 1
        return 2 if in_section else None

    tiered = [(t, i, c) for i, c in enumerate(chunks) if (t := tier(c)) is not None]
    return [c for _, _, c in sorted(tiered, key=lambda x: (x[0], x[1]))][:max_chunks]


def _passages(chunks: Sequence[Chunk], start: int = 1) -> tuple[str, dict[str, Chunk]]:
    ids = {f"p{i + start}": c for i, c in enumerate(chunks)}
    payload = [{"id": pid, "section": c.section, "text": c.text} for pid, c in ids.items()]
    return json.dumps(payload, ensure_ascii=False, indent=1), ids


def batch_chunks(chunks: Sequence[Chunk], max_chars: int) -> list[list[Chunk]]:
    """Consecutive groups whose passage text stays under max_chars (one chunk at least)."""
    batches: list[list[Chunk]] = []
    size = 0
    for chunk in chunks:
        if batches and size + len(chunk.text) <= max_chars:
            batches[-1].append(chunk)
            size += len(chunk.text)
        else:
            batches.append([chunk])
            size = len(chunk.text)
    return batches


def _call[T: BaseModel](llm: LLMClient, prompt: Prompt, values: dict[str, str],
                        schema: type[T], sensitivity: str, stats: E4Stats,
                        schema_version: str) -> T | None:
    content = prompt.render(**values)
    role = "long_public" if sensitivity == "public" and len(content) > LONG_PROMPT_CHARS \
        else "bulk"
    stats.llm_calls += 1
    try:
        return llm.structured([{"role": "user", "content": content}], schema,
                              schema_version=schema_version, temperature=0.0, role=role,
                              sensitivity=sensitivity, prompt=prompt, max_tokens=3000).value
    except CallBudgetExhausted:
        raise
    except (LLMValidationError, NoProviderAvailable) as exc:
        stats.llm_failures += 1
        stats.failure_reasons.append(f"{type(exc).__name__}: {exc}"[:200])
        return None


def _extractor(prompt: Prompt, kind: str) -> str:
    """Prompt identity plus the quote matcher version (D3 changes what verifies)."""
    return f"e4-{kind}/{prompt.version}+{prompt.sha256[:8]}+{MATCHER_VERSION}"


class QuoteVerifier:
    """Finds quotes in canonical text and builds EvidenceRecords for the verified ones."""

    def __init__(self, ctx: EngineContext, paper: PaperRecord, chunks: Sequence[Chunk],
                 text_of: TextOf, stats: E4Stats, extractor: str, abstract_only: bool,
                 engine: str = ENGINE, version: str = VERSION) -> None:
        self.engine, self.version = engine, version
        self.ctx, self.paper, self.chunks = ctx, paper, list(chunks)
        self.text_of, self.stats = text_of, stats
        self.extractor, self.abstract_only = extractor, abstract_only
        self.records: dict[str, EvidenceRecord] = {}

    def add(self, chunk: Chunk | None, quote: str, evidence_type: EvidenceType,
            rationale: str | None, confidence: float) -> str | None:
        """The verified record's evidence ID, or None when the quote is not found."""
        self.stats.proposed += 1
        located = self._locate(chunk, quote) if chunk is not None else None
        if located is None:
            self.stats.dropped_unverified += 1
            return None
        text, start, end, owner, case_folded = located
        self.stats.verified += 1
        stored = text[start:end]
        eid = evidence_id(owner.chunk_id, evidence_type.value, start, end, self.extractor)
        if eid in self.records:
            return eid
        self.records[eid] = EvidenceRecord(
            evidence_id=eid, paper_id=self.paper.paper_id, chunk_id=owner.chunk_id,
            evidence_type=evidence_type, quote=stored, char_start=start, char_end=end,
            quote_verified=True, abstract_only=self.abstract_only, rationale=rationale,
            extractor_version=self.extractor, confidence=confidence,
            **self.ctx.prov(self.engine, self.version))
        self.stats.stored += 1
        self.stats.audited_ok += int(text[start:end] == stored)
        if case_folded:
            self.stats.case_folded_ids.append(eid)
        return eid

    def _locate(self, chunk: Chunk, quote: str) -> tuple[str, int, int, Chunk, bool] | None:
        canonical = self.text_of(chunk.document_id)
        if canonical is not None:
            found = locate_quote_match(canonical, quote,
                                       hint=(chunk.char_start, chunk.char_end))
            if found is None:
                return None
            owner = next((c for c in self.chunks if c.document_id == chunk.document_id
                          and c.char_start <= found.start < c.char_end), chunk)
            return canonical, found.start, found.end, owner, found.case_folded
        local = locate_quote_match(chunk.text, quote)
        if local is None:
            return None
        # Without stored canonical text, offsets are the chunk's offsets plus the local ones.
        text = " " * chunk.char_start + chunk.text
        return (text, chunk.char_start + local.start, chunk.char_start + local.end, chunk,
                local.case_folded)


def extract_gap_candidates(ctx: EngineContext, paper: PaperRecord, chunks: Sequence[Chunk],
                           text_of: TextOf, llm: LLMClient, *, max_chunks: int = 12,
                           max_items: int = 8, abstract_only: bool = False,
                           ) -> tuple[list[EvidenceRecord], E4Stats]:
    stats = E4Stats(papers=1)
    picked = select_gap_chunks(chunks, max_chunks)
    if not picked:
        return [], stats
    prompt = load_prompt("e4_gap_source", "v1")
    passages, ids = _passages(picked)
    out = _call(llm, prompt, {"paper_title": paper.title, "passages_json": passages,
                              "max_items": str(max_items)}, GapItems, "public", stats,
                "e4-gap-items-v1")
    verifier = QuoteVerifier(ctx, paper, chunks, text_of, stats, _extractor(prompt, "gap"),
                         abstract_only)
    for item in (out.items if out else [])[:max_items]:
        explicit = item.gap_type == "EXPLICIT"
        verifier.add(ids.get(item.passage_id), item.quote,
                     EvidenceType.GAP_EXPLICIT if explicit else EvidenceType.GAP_IMPLICIT,
                     None if explicit else item.restatement, item.confidence)
    return list(verifier.records.values()), stats


def baseline_gap_candidates(ctx: EngineContext, paper: PaperRecord, chunks: Sequence[Chunk],
                            text_of: TextOf, *, max_chunks: int = 12,
                            abstract_only: bool = False) -> tuple[list[EvidenceRecord], E4Stats]:
    """Regex-only baseline: every cue sentence in the selected chunks, no LLM."""
    stats = E4Stats(papers=1)
    verifier = QuoteVerifier(ctx, paper, chunks, text_of, stats, REGEX_EXTRACTOR, abstract_only)
    for chunk in select_gap_chunks(chunks, max_chunks):
        for match in _SENTENCE.finditer(chunk.text):
            if GAP_CUES.search(match.group(0)):
                verifier.add(chunk, match.group(0), EvidenceType.GAP_EXPLICIT, None, 0.3)
    return list(verifier.records.values()), stats


def extract_competitor_evidence(ctx: EngineContext, paper: PaperRecord,
                                chunks: Sequence[Chunk], claims: Sequence[dict[str, Any]],
                                text_of: TextOf, llm: LLMClient, *, max_chunks: int = 12,
                                max_items: int = 12, abstract_only: bool = False,
                                ) -> tuple[list[EvidenceRecord], E4Stats]:
    """The prompt contains the idea's claims, so it is private (C4)."""
    stats = E4Stats(papers=1)
    picked = list(chunks)[:max_chunks]
    if not picked or not claims:
        return [], stats
    prompt = load_prompt("e4_competitor", "v1")
    claims_json = json.dumps([{"claim_id": c["claim_id"], "text": c["text"]} for c in claims],
                             ensure_ascii=False)
    items: list[CompetitorItem] = []
    ids: dict[str, Chunk] = {}
    start = 1
    for batch in batch_chunks(picked, PRIVATE_BATCH_CHARS):
        passages, batch_ids = _passages(batch, start)
        start += len(batch)
        ids.update(batch_ids)
        out = _call(llm, prompt, {"paper_title": paper.title, "passages_json": passages,
                                  "claims_json": claims_json, "max_items": str(max_items)},
                    CompetitorItems, "private", stats, "e4-competitor-items-v1")
        items += out.items if out else []
    verifier = QuoteVerifier(ctx, paper, chunks, text_of, stats, _extractor(prompt, "comp"),
                         abstract_only)
    known = {c["claim_id"] for c in claims}
    for item in items[:max_items]:
        if item.claim_id not in known:
            stats.proposed += 1
            stats.dropped_unverified += 1
            continue
        verifier.add(ids.get(item.passage_id), item.quote, EvidenceType(item.evidence_type),
                     f"strength={item.strength}; claim={item.claim_id}", item.confidence)
    return list(verifier.records.values()), stats


def extract_closure_evidence(ctx: EngineContext, paper: PaperRecord, chunks: Sequence[Chunk],
                             condition_id: str, condition_text: str, source_title: str,
                             text_of: TextOf, llm: LLMClient, *, max_chunks: int = 12,
                             max_items: int = 8, abstract_only: bool = False,
                             ) -> tuple[list[EvidenceRecord], E4Stats]:
    stats = E4Stats(papers=1)
    picked = list(chunks)[:max_chunks]
    if not picked:
        return [], stats
    prompt = load_prompt("e4_closure", "v1")
    passages, ids = _passages(picked)
    out = _call(llm, prompt, {"paper_title": paper.title, "passages_json": passages,
                              "condition_text": condition_text, "source_title": source_title,
                              "max_items": str(max_items)},
                ClosureItems, "public", stats, "e4-closure-items-v1")
    verifier = QuoteVerifier(ctx, paper, chunks, text_of, stats, _extractor(prompt, "closure"),
                         abstract_only)
    for item in (out.items if out else [])[:max_items]:
        flag = "true" if item.describes_source_paper else "false"
        verifier.add(ids.get(item.passage_id), item.quote, EvidenceType.RESULT,
                     f"strength={item.strength}; condition={condition_id}; "
                     f"describes_source_paper={flag}", item.confidence)
    return list(verifier.records.values()), stats


@dataclass(frozen=True)
class ClosurePassage:
    """One passage offered to the batched closure extraction (Phase 4B, E5 input)."""

    chunk: Chunk
    paper: PaperRecord
    abstract_only: bool


@dataclass(frozen=True)
class ClosureFinding:
    item: ClosureItem
    evidence: EvidenceRecord | None  # None when the quote could not be verified
    case_folded: bool


@dataclass
class ClosureBatch:
    findings: dict[int, ClosureFinding]
    provider: str | None
    model: str | None
    failed: str | None
    stats: E4Stats


def extract_closure_batch(ctx: EngineContext, passages: Sequence[ClosurePassage],
                          condition_id: str, condition_text: str, source_title: str,
                          text_of: TextOf, llm: LLMClient, *, max_items: int = 12,
                          sample_index: int = 0, temperature: float = 0.0) -> ClosureBatch:
    """One LLM call for all passages of one condition, from several papers. Each quote is
    verified against its own paper's canonical text (C3/D3); at most one finding per
    passage. CallBudgetExhausted and NoProviderAvailable propagate (the run is incomplete,
    V10); a validation failure is returned as `failed`."""
    stats = E4Stats(papers=len({p.paper.paper_id for p in passages}))
    if not passages:
        return ClosureBatch({}, None, None, None, stats)
    prompt = load_prompt("e4_closure_batch", "v1")
    ids = {f"p{i + 1}": i for i in range(len(passages))}
    payload = [{"id": pid, "paper": passages[i].paper.title, "section": passages[i].chunk.section,
                "text": passages[i].chunk.text} for pid, i in ids.items()]
    content = prompt.render(condition_text=condition_text, source_title=source_title,
                            max_items=str(max_items),
                            passages_json=json.dumps(payload, ensure_ascii=False, indent=1))
    role = "long_public" if len(content) > LONG_PROMPT_CHARS else "bulk"
    stats.llm_calls += 1
    try:
        result = llm.structured([{"role": "user", "content": content}], ClosureItems,
                                schema_version="e4-closure-batch-v1", temperature=temperature,
                                sample_index=sample_index, role=role, sensitivity="public",
                                prompt=prompt, max_tokens=3000)
    except LLMValidationError as exc:
        stats.llm_failures += 1
        return ClosureBatch({}, None, None, f"{type(exc).__name__}: {exc}"[:200], stats)
    extractor = _extractor(prompt, "closure")
    findings: dict[int, ClosureFinding] = {}
    for item in result.value.items[:max_items]:
        index = ids.get(item.passage_id)
        if index is None or index in findings:
            stats.proposed += 1
            stats.dropped_unverified += 1
            continue
        passage = passages[index]
        verifier = QuoteVerifier(ctx, passage.paper, [passage.chunk], text_of, stats, extractor,
                             passage.abstract_only)
        flag = "true" if item.describes_source_paper else "false"
        verifier.add(passage.chunk, item.quote, EvidenceType.RESULT,
                     f"strength={item.strength}; condition={condition_id}; "
                     f"describes_source_paper={flag}", item.confidence)
        record = next(iter(verifier.records.values()), None)
        findings[index] = ClosureFinding(item, record, bool(
            record and record.evidence_id in stats.case_folded_ids))
    return ClosureBatch(findings, result.provider, result.model, None, stats)
