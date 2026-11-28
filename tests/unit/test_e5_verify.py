"""E5 assessment core with the mock LLM and mock NLI: fast and full profiles (V9), second
opinions only where needed, scope matching, incomplete runs (V10)."""

from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from adapters.mocks import MockNLI
from contracts import Chunk, ClosureCondition, GapObject, PaperRecord
from core.config.e5 import E5Thresholds
from core.llm import LLMCache, LLMClient, MockLLM, NoProviderAvailable, QuotaScheduler
from engines.e4_evidence.roles import ClosureItems
from engines.e5_verify.rules import CoverageRecord
from engines.e5_verify.verify import (
    Passage,
    SecondOpinion,
    assess_gap,
    quote_premise,
    scope_match,
)
from tests.fakes.openai_server import FakeClock
from tests.unit.test_e4 import CTX, PROV

COND_TEXT = "LoRA applied to MLP layers improves accuracy over attention-only LoRA"
CONDITION = ClosureCondition(condition_id="K-1", gap_id="G-1", text=COND_TEXT, required=True,
                             review_state="FROZEN", frozen_at=datetime(2026, 11, 1, tzinfo=UTC),
                             version=1, **PROV)
GAP = GapObject(gap_id="G-1", statement="We leave MLP layers to future work.",
                evidence_ids=["E-0"], source_paper_ids=["P-SRC"], t0=date(2021, 6, 17),
                specificity_ok=True, corroboration_count=1, eligible=True, version=1, **PROV)
TEXTS = {
    "D-A": "We show that LoRA applied to MLP layers improves accuracy over attention-only "
           "LoRA on GLUE.",
    "D-B": "Our survey describes many adapter methods without new experiments.",
}
COVERAGE = CoverageRecord(full_text_papers=20, passages_per_condition={"K-1": 10},
                          sources_used=3, affecting_skips=[])


def passage(doc: str) -> Passage:
    text = TEXTS[doc]
    chunk = Chunk(chunk_id=f"C-{doc}", document_id=doc, paper_id=f"P-{doc}", section="5 Results",
                  char_start=0, char_end=len(text), text=text, chunker_version="t", **PROV)
    paper = PaperRecord(paper_id=f"P-{doc}", title=f"Paper {doc}", **PROV)
    return Passage(chunk, paper, 1.0, False, date(2022, 1, 1), True)


def client(calls: list[str], opinion: str = "full",
           fail_closure: Exception | None = None) -> LLMClient:
    def closure(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
        calls.append("closure")
        if fail_closure is not None:
            raise fail_closure
        return {"items": [{"passage_id": "p1", "quote": TEXTS["D-A"], "strength": "DEMONSTRATED",
                           "describes_source_paper": False, "confidence": 0.9}]}

    def second(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
        calls.append("second")
        return {"verdict": opinion, "reason": "test"}

    return LLMClient([], cache=LLMCache(Path("unused")),
                     scheduler=QuotaScheduler(clock=FakeClock()),
                     mock=MockLLM({ClosureItems: closure, SecondOpinion: second}))


def text_of(doc: str) -> str | None:
    return TEXTS.get(doc)


def run(llm: LLMClient, **kw: Any) -> Any:
    return assess_gap(CTX, GAP, [CONDITION], {"K-1": [passage("D-A"), passage("D-B")]},
                      COVERAGE, "LoRA", text_of, llm, MockNLI(), E5Thresholds(), **kw)


def test_fast_profile_one_sample_and_a_second_opinion_only_for_the_candidate() -> None:
    calls: list[str] = []
    result = run(client(calls))
    assert calls == ["closure", "second"]  # D-B has no extraction: no second opinion
    (cond,) = result.conditions
    assert cond.state == "MET" and result.gap_result.status == "CLOSED"
    assert cond.support_ids and result.evidence[0].quote == TEXTS["D-A"]
    assert result.evidence[0].char_start == 0 and result.incomplete is None


def test_full_profile_three_samples_with_majority_vote() -> None:
    calls: list[str] = []
    result = run(client(calls), samples=3, second_opinion_for_all=True)
    assert calls.count("closure") == 3 and calls.count("second") == 1
    assert result.conditions[0].state == "MET"


def test_second_opinion_disagreement_keeps_the_gap_undetermined() -> None:
    result = run(client([], opinion="none"))
    assert result.conditions[0].state == "UNDETERMINED"
    assert result.gap_result.status == "UNDETERMINED"


def test_an_exhausted_provider_marks_the_run_incomplete_without_a_verdict() -> None:
    result = run(client([], fail_closure=NoProviderAvailable("all keys retired")))
    assert result.incomplete and result.gap_result is None


def test_scope_match_needs_every_condition_qualifier() -> None:
    assert scope_match("QLoRA at 65B on MMLU", "QLoRA reaches 65B scale and MMLU 5-shot")
    assert not scope_match("QLoRA at 65B on MMLU", "QLoRA at 33B on MMLU")
    assert scope_match("reports accuracy gains", "anything")


# --- 0.2 NLI premise = the verified quote in its enclosing sentence(s) --------------------

LONG = ("Intro sentence about adapters. We show that LoRA applied to MLP layers improves "
        "accuracy over attention-only LoRA on GLUE. Other text follows here.")


def test_quote_premise_expands_to_the_enclosing_sentence() -> None:
    start = LONG.index("LoRA applied")
    end = start + len("LoRA applied to MLP layers improves accuracy")
    assert quote_premise(LONG, start, end) == ("We show that LoRA applied to MLP layers "
                                               "improves accuracy over attention-only LoRA "
                                               "on GLUE.")
    whole = LONG.index("We show")
    assert quote_premise(LONG, whole, LONG.index(" Other")) == LONG[whole:LONG.index(" Other")]


def test_quote_premise_stays_inside_the_chunk_and_a_length_cap() -> None:
    text = "x" * 2000
    p = quote_premise(text, 900, 950)
    assert 50 <= len(p) <= 600 and p in text


class RecordingNLI(MockNLI):
    def __init__(self) -> None:
        super().__init__()
        self.pairs: list[tuple[str, str]] = []

    def predict(self, pairs: Sequence[tuple[str, str]]) -> Any:
        self.pairs += list(pairs)
        return super().predict(pairs)


def test_nli_uses_the_quote_premise_for_extracted_passages_and_the_chunk_otherwise() -> None:
    TEXTS["D-L"] = LONG
    quote = "LoRA applied to MLP layers improves accuracy over attention-only LoRA on GLUE"

    def closure(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
        return {"items": [{"passage_id": "p1", "quote": quote, "strength": "DEMONSTRATED",
                           "describes_source_paper": False, "confidence": 0.9}]}

    llm = LLMClient([], cache=LLMCache(Path("unused")),
                    scheduler=QuotaScheduler(clock=FakeClock()),
                    mock=MockLLM({ClosureItems: closure,
                                  SecondOpinion: lambda m: {"verdict": "full", "reason": "t"}}))
    nli = RecordingNLI()
    result = assess_gap(CTX, GAP, [CONDITION], {"K-1": [passage("D-L"), passage("D-B")]},
                        COVERAGE, "LoRA", text_of, llm, nli, E5Thresholds())
    premises = [p for p, _ in nli.pairs]
    assert premises[0] == ("We show that LoRA applied to MLP layers improves accuracy over "
                           "attention-only LoRA on GLUE.")
    assert premises[1] == TEXTS["D-B"]
    feats = result.features["K-1"]
    assert feats[0].premise == "quote" and feats[1].premise == "chunk"


def test_bit_widths_are_qualifiers_and_the_regex_has_no_control_bytes() -> None:
    """D-171: a `\b` in the qualifier regex had become a backspace byte, so "4-bit" was read
    as "4"; a passage about 4 GPUs then matched a 4-bit condition."""
    from pathlib import Path

    from engines.e5_verify.conditions import condition_qualifiers

    assert condition_qualifiers("Fine-tune with 4-bit NF4 and 3-bits") == ["4-bit", "nf4", "3-bits"]
    assert not scope_match("Fine-tune with 4-bit quantization.", "We train on 4 GPUs.")
    assert scope_match("Fine-tune with 4-bit quantization.", "We use 4-bit weights.")
    root = Path(__file__).resolve().parents[2]
    for folder in ("engines", "orchestration", "core", "eval", "adapters", "api"):
        for path in (root / folder).rglob("*.py"):
            assert "\x08" not in path.read_text(encoding="utf-8"), path
