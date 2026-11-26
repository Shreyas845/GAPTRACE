"""E4 role-conditioned extraction (Addendum 3 Part D) on synthetic chunks with a mock LLM."""

from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from contracts import Chunk, PaperRecord
from contracts.enums import EvidenceType
from core.config import PROFILES
from core.llm import LLMCache, LLMClient, MockLLM, QuotaScheduler
from engines.common import EngineContext
from engines.e4_evidence.roles import (
    ClosureItems,
    CompetitorItems,
    GapItems,
    baseline_gap_candidates,
    batch_chunks,
    extract_closure_evidence,
    extract_competitor_evidence,
    extract_gap_candidates,
    select_gap_chunks,
)
from tests.fakes.openai_server import FakeClock

CTX = EngineContext(run_id="R-E4TEST", as_of=date(2026, 12, 1), is_mock=True,
                    profile=PROFILES["fast"], corpus_snapshot_id="S-test")
NOW = datetime(2026, 11, 26, tzinfo=UTC)
PROV: dict[str, Any] = {"run_id": "R-E4TEST", "created_at": NOW, "producer": "test@1",
                        "is_mock": True}
SECTIONS = [
    ("Abstract", "We present a fixture reader for retrieved passages."),
    ("3 Experiments", "We evaluate on two benchmarks and report accuracy."),
    ("5 Limitations", "Our reader processes every passage at full length. We leave passage "
                      "compression to future work."),
    ("6 Conclusion", "The approach did not consider multilingual queries."),
]
CANONICAL = "\n\n".join(text for _, text in SECTIONS)
PAPER = PaperRecord(paper_id="P-1", title="Fixture paper", **PROV)


def chunks() -> list[Chunk]:
    out, offset = [], 0
    for i, (section, text) in enumerate(SECTIONS):
        out.append(Chunk(chunk_id=f"C-{i}", document_id="D-1", paper_id="P-1", section=section,
                         char_start=offset, char_end=offset + len(text), text=text,
                         chunker_version="t", **PROV))
        offset += len(text) + 2
    return out


def text_of(document_id: str) -> str | None:
    return CANONICAL if document_id == "D-1" else None


def mock_client(responders: dict[type, Any]) -> LLMClient:
    return LLMClient([], cache=LLMCache(Path("unused")),
                     scheduler=QuotaScheduler(clock=FakeClock()),
                     mock=MockLLM(responders))


def test_gap_chunks_are_selected_by_section_and_cue_and_capped() -> None:
    picked = select_gap_chunks(chunks(), max_chunks=12)
    assert [c.section for c in picked] == ["5 Limitations", "6 Conclusion"]
    assert len(select_gap_chunks(chunks(), max_chunks=1)) == 1


def test_verified_gap_quotes_are_stored_with_exact_offsets_and_inventions_dropped() -> None:
    def respond(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
        return {"items": [
            {"passage_id": "p1", "quote": "We leave passage compression to future work.",
             "gap_type": "EXPLICIT", "restatement": "Compression untested.", "confidence": 0.9},
            {"passage_id": "p2", "quote": "The approach did not consider multilingual queries.",
             "gap_type": "IMPLICIT", "restatement": "Only English.", "confidence": 0.6},
            {"passage_id": "p1", "quote": "We never tested the reader on tables.",
             "gap_type": "EXPLICIT", "restatement": "Invented.", "confidence": 0.9}]}

    records, stats = extract_gap_candidates(CTX, PAPER, chunks(), text_of,
                                            mock_client({GapItems: respond}), max_items=8)
    assert stats.proposed == 3 and stats.verified == 2 and stats.dropped_unverified == 1
    assert stats.verification_rate == 1.0
    for record in records:
        assert CANONICAL[record.char_start:record.char_end] == record.quote
        assert record.quote_verified
    types = {EvidenceType(r.evidence_type).value: r for r in records}
    assert set(types) == {"GAP_EXPLICIT", "GAP_IMPLICIT"}
    assert types["GAP_IMPLICIT"].rationale == "Only English."
    assert types["GAP_EXPLICIT"].rationale is None  # rationale is for implicit gaps only
    assert types["GAP_EXPLICIT"].chunk_id == "C-2"
    assert types["GAP_EXPLICIT"].extractor_version.startswith("e4-gap/v1+")


def test_validation_failure_drops_the_paper_and_counts_it() -> None:
    def broken(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
        return {"items": [{"passage_id": "p1"}]}  # missing required fields

    records, stats = extract_gap_candidates(CTX, PAPER, chunks(), text_of,
                                            mock_client({GapItems: broken}), max_items=8)
    assert records == [] and stats.llm_failures == 1


def test_regex_baseline_finds_cue_sentences_without_an_llm() -> None:
    records, stats = baseline_gap_candidates(CTX, PAPER, chunks(), text_of)
    quotes = {r.quote for r in records}
    assert "We leave passage compression to future work." in quotes
    assert "The approach did not consider multilingual queries." in quotes
    assert stats.llm_calls == 0
    assert all(CANONICAL[r.char_start:r.char_end] == r.quote for r in records)


def test_competitor_evidence_records_strength_and_claim() -> None:
    def respond(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
        return {"items": [{"claim_id": "CL-1", "passage_id": "p1",
                           "quote": "We evaluate on two benchmarks and report accuracy.",
                           "evidence_type": "RESULT", "strength": "DEMONSTRATED",
                           "confidence": 0.8}]}

    claims = [{"claim_id": "CL-1", "text": "Compression keeps accuracy."}]
    records, stats = extract_competitor_evidence(CTX, PAPER, chunks(), claims, text_of,
                                                 mock_client({CompetitorItems: respond}))
    (record,) = records
    assert record.evidence_type == "RESULT" and stats.verified == 1
    assert record.rationale == "strength=DEMONSTRATED; claim=CL-1"


def test_closure_evidence_flags_passages_about_the_source_paper() -> None:
    def respond(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
        return {"items": [{"passage_id": "p1",
                           "quote": "We present a fixture reader for retrieved passages.",
                           "strength": "CLAIMED", "describes_source_paper": True,
                           "confidence": 0.4}]}

    records, _ = extract_closure_evidence(CTX, PAPER, chunks()[:1], "K-1", "A condition.",
                                          "Source paper", text_of,
                                          mock_client({ClosureItems: respond}))
    (record,) = records
    assert record.evidence_type == "RESULT"
    assert "describes_source_paper=true" in (record.rationale or "")
    assert "condition=K-1" in (record.rationale or "")


def test_cue_chunks_outrank_uncued_gap_sections_under_the_cap() -> None:
    """D-109: a long conclusion without cues must not crowd out a stated gap elsewhere."""
    texts = [("8 Conclusion", f"Summary sentence number {i}.") for i in range(5)]
    texts.insert(0, ("4.2 Method", "We leave adapters for MLP layers to future work."))
    made = [Chunk(chunk_id=f"K-{i}", document_id="D-9", paper_id="P-9", section=s,
                  char_start=i * 100, char_end=i * 100 + len(t), text=t, chunker_version="t",
                  **PROV) for i, (s, t) in enumerate(texts)]
    picked = select_gap_chunks(made, max_chunks=2)
    assert [c.chunk_id for c in picked] == ["K-0", "K-1"]


def test_private_competitor_prompts_are_split_into_batches_with_unique_passage_ids() -> None:
    from engines.e4_evidence import roles

    seen: list[str] = []

    def respond(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
        seen.append(messages[-1]["content"])
        return {"items": []}

    original = roles.PRIVATE_BATCH_CHARS
    roles.PRIVATE_BATCH_CHARS = 60  # forces one chunk per batch for these short chunks
    try:
        _, stats = extract_competitor_evidence(
            CTX, PAPER, chunks(), [{"claim_id": "c1", "text": "A reader."}], text_of,
            mock_client({CompetitorItems: respond}))
    finally:
        roles.PRIVATE_BATCH_CHARS = original
    assert stats.llm_calls == len(seen) == 4
    assert all(f'"id": "p{i + 1}"' in seen[i] for i in range(4))
    assert batch_chunks(chunks(), 10_000) == [chunks()]


def test_case_folded_quotes_are_stored_as_the_canonical_slice_and_listed() -> None:
    def respond(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
        return {"items": [{"passage_id": "p1", "quote": "WE LEAVE PASSAGE COMPRESSION TO "
                           "FUTURE WORK.", "gap_type": "EXPLICIT", "restatement": "x",
                           "confidence": 0.9}]}

    records, stats = extract_gap_candidates(CTX, PAPER, chunks(), text_of,
                                            mock_client({GapItems: respond}), max_items=8)
    (record,) = records
    assert record.quote == "We leave passage compression to future work."
    assert stats.case_folded_ids == [record.evidence_id]
