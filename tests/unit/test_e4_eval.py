"""F2 eval-e4 scoring on synthetic chunks (no network, no database, no gold files)."""

from collections.abc import Sequence
from datetime import date
from typing import Any

from engines.e4_evidence.roles import GapItems
from eval.e4_eval import (
    RowEval,
    evaluate_row,
    human_verified,
    summarize,
    token_overlap,
)
from eval.gold_loaders import GapRow, PaperRef
from tests.unit.test_e4 import CTX, PAPER, chunks, mock_client, text_of


def row(quote: str, notes: str = "HUMAN_VERIFIED: NO (check, then 'HUMAN_VERIFIED: YES')"
        ) -> GapRow:
    return GapRow("R-1", "t", "nlp", PaperRef("arxiv", "2000.00001"), 2020, quote, "5",
                  "EXPLICIT", None, None, "", "OPEN", 3, notes, "f.csv", 2)


def test_token_overlap_is_the_share_of_gold_tokens_found() -> None:
    assert token_overlap("leave passage compression", "We leave passage compression.") == 1.0
    assert token_overlap("a b c d", "a b") == 0.5
    assert token_overlap("", "anything") == 0.0


def test_human_verified_reads_only_the_first_marker() -> None:
    assert not human_verified("HUMAN_VERIFIED: NO (then change to 'HUMAN_VERIFIED: YES, X')")
    assert human_verified("HUMAN_VERIFIED: YES, Thanuj, 2026-11-20")
    assert not human_verified("no marker")


def test_row_recovered_by_llm_and_regex_with_full_verification() -> None:
    def respond(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
        return {"items": [
            {"passage_id": "p1", "quote": "We leave passage compression to future work.",
             "gap_type": "EXPLICIT", "restatement": "x", "confidence": 0.9},
            {"passage_id": "p1", "quote": "Invented sentence not in the paper.",
             "gap_type": "EXPLICIT", "restatement": "x", "confidence": 0.9}]}

    result = evaluate_row(CTX, row("We leave passage compression to future work."), PAPER,
                          chunks(), text_of, mock_client({GapItems: respond}),
                          max_chunks=12, max_items=8)
    assert result.status == "evaluated" and result.gold_in_canonical
    assert result.gold_in_selected_chunks and not result.human_verified
    assert result.llm is not None and result.llm.recovered
    assert result.llm.stats.dropped_unverified == 1
    assert result.llm.audited_ok == result.llm.audited == 1
    assert result.regex is not None and result.regex.recovered
    summary = summarize([result, RowEval("R-2", "scm", "doi:x", "source_not_in_snapshot",
                                         False)])
    assert summary["llm"]["recovered"] == 1 and summary["llm"]["verification_rate"] == 1.0
    assert summary["llm"]["drop_rate"] == 0.5
    assert summary["status_counts"] == {"evaluated": 1, "source_not_in_snapshot": 1}
    assert summary["human_verified_rows"] == 0


def test_a_near_miss_is_reported_not_counted_as_recovered() -> None:
    def respond(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
        return {"items": [{"passage_id": "p1", "quote": "Our reader processes every passage "
                           "at full length.", "gap_type": "IMPLICIT", "restatement": "x",
                           "confidence": 0.5}]}

    gold = "Our reader processes every passage, so compression is left to future work."
    result = evaluate_row(CTX, row(gold), PAPER, chunks(), text_of,
                          mock_client({GapItems: respond}), max_chunks=12, max_items=8)
    assert result.llm is not None
    assert not result.llm.recovered and result.llm.near_miss
    assert result.gold_in_canonical is False
    assert date(2026, 12, 1) == CTX.as_of
