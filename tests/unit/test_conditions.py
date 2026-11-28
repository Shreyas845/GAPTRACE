"""Part B: condition review (D5), freezing (D4) and the critic from another provider."""

import json
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from contracts import GapObject
from contracts.ids import condition_id
from core.llm import LLMCache, LLMClient, MockLLM, QuotaScheduler
from engines.e5_verify.conditions import (
    ConditionDraft,
    ConditionDrafts,
    ConditionsNotFrozen,
    CriticNotes,
    assert_frozen_for_retrieval,
    form_conditions,
    qualifier_coverage,
    revise_condition,
    validate_drafts,
)
from tests.fakes.openai_server import FakeClock, FakeOpenAIServer, chat_response
from tests.unit.test_e4 import CTX, PROV
from tests.unit.test_llm_routing import cfg

GAP_TEXT = ("We leave the empirical investigation of adapting the MLP layers, LayerNorm layers, "
            "and biases to a future work.")
GAP = GapObject(gap_id="G-0000000000000001", statement=GAP_TEXT, evidence_ids=["E-1"],
                source_paper_ids=["P-1"], t0=date(2021, 6, 17), specificity_ok=True,
                corroboration_count=1, eligible=True, version=1, **PROV)
NOW = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)
GOOD = [
    {"text": "A published study applies LoRA adapters to the MLP layers of a Transformer "
             "language model and reports task accuracy against LoRA on attention weights "
             "only.", "scope": "MLP layers", "setting": None, "metric": "task accuracy",
     "comparison": "attention-only LoRA", "required": True, "or_group": None},
    {"text": "A published study adapts LayerNorm parameters and biases together with LoRA and "
             "reports whether quality changes compared with LoRA alone.",
     "scope": "LayerNorm and biases", "setting": None, "metric": None,
     "comparison": "LoRA alone", "required": True, "or_group": None},
]


def d(text: str) -> dict[str, Any]:
    return {"text": text, "scope": None, "setting": None, "metric": None,
            "comparison": None, "required": True, "or_group": None}


def test_deterministic_checks_decide_rejection() -> None:
    drafts = [ConditionDraft.model_validate(x) for x in (
        d(""),
        d(" ".join(["word"] * 41)),
        d(GAP_TEXT.replace("We leave", "Leave")),  # copies the gap sentence
        GOOD[0],
        {**GOOD[0], "text": str(GOOD[0]["text"]).replace("A published", "One published")},
    )]
    reviews = validate_drafts(drafts, GAP_TEXT)
    assert [r.state for r in reviews] == ["REJECTED", "REJECTED", "REJECTED", "VALIDATED",
                                          "REJECTED"]
    assert reviews[0].reasons == ["empty"]
    assert reviews[1].reasons == ["too_long:41_words"]
    assert reviews[2].reasons[0].startswith("copies_gap:jaccard=")
    assert reviews[4].reasons == ["duplicate_of:3"]  # the index of the earlier sibling


def mock(responses: dict[type, list[dict[str, Any]]]) -> LLMClient:
    queues = {schema: list(items) for schema, items in responses.items()}
    seen: list[str] = []

    def responder(schema: type) -> Any:
        def respond(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
            seen.append(messages[-1]["content"])
            return queues[schema].pop(0)
        return respond

    client = LLMClient([], cache=LLMCache(Path("unused")),
                       scheduler=QuotaScheduler(clock=FakeClock()),
                       mock=MockLLM({s: responder(s) for s in queues}))
    client.seen = seen  # type: ignore[attr-defined]
    return client


OK_NOTES = {"notes": [{"index": 0, "checkable": True, "keeps_qualifiers": True, "note": "ok"},
                      {"index": 1, "checkable": True, "keeps_qualifiers": True, "note": "ok"}]}


def test_validated_conditions_are_frozen_with_timestamp_and_content_ids() -> None:
    llm = mock({ConditionDrafts: [{"conditions": GOOD}], CriticNotes: [OK_NOTES]})
    result = form_conditions(CTX, GAP, GAP_TEXT, "LoRA", llm, now=NOW)
    assert result.outcome == "frozen" and result.attempts == 1
    assert len(result.frozen) == 2 and result.rejected == []
    for c in result.frozen:
        assert c.review_state == "FROZEN" and c.frozen_at == NOW and c.version == 1
        assert c.condition_id == condition_id(GAP.gap_id, c.text, 1)
    assert len(result.content_hash) == 64
    assert_frozen_for_retrieval(GAP.gap_id, result.frozen)


def test_one_regeneration_with_feedback_then_conditions_not_formed() -> None:
    copied = {"conditions": [d(GAP_TEXT)]}
    notes = {"notes": [{"index": 0, "checkable": False, "keeps_qualifiers": True,
                        "note": "copies the gap"}]}
    llm = mock({ConditionDrafts: [copied, copied], CriticNotes: [notes, notes]})
    result = form_conditions(CTX, GAP, GAP_TEXT, "LoRA", llm, now=NOW)
    assert result.outcome == "conditions_not_formed" and result.attempts == 2
    assert result.frozen == [] and all(c.review_state == "REJECTED" for c in result.rejected)
    second_prompt = llm.seen[2]  # type: ignore[attr-defined]  # generate, critic, generate
    assert "copies_gap" in second_prompt and "copies the gap" in second_prompt
    with pytest.raises(ConditionsNotFrozen):
        assert_frozen_for_retrieval(GAP.gap_id, result.frozen)


def test_regeneration_that_succeeds_freezes_the_second_attempt() -> None:
    llm = mock({ConditionDrafts: [{"conditions": [d(GAP_TEXT)]}, {"conditions": GOOD}],
                CriticNotes: [{"notes": []}, OK_NOTES]})
    result = form_conditions(CTX, GAP, GAP_TEXT, "LoRA", llm, now=NOW)
    assert result.outcome == "frozen" and result.attempts == 2 and len(result.frozen) == 2


def test_frozen_guard_rejects_drafts_tampering_and_wrong_gap() -> None:
    llm = mock({ConditionDrafts: [{"conditions": GOOD}], CriticNotes: [OK_NOTES]})
    frozen = form_conditions(CTX, GAP, GAP_TEXT, "LoRA", llm, now=NOW).frozen
    tampered = [frozen[0].model_copy(update={"text": frozen[0].text + " edited"})]
    draft = [frozen[0].model_copy(update={"review_state": "VALIDATED", "frozen_at": None})]
    for bad, gap in ((tampered, GAP.gap_id), (draft, GAP.gap_id), (frozen, "G-other"),
                     ([], GAP.gap_id)):
        with pytest.raises(ConditionsNotFrozen):
            assert_frozen_for_retrieval(gap, bad)


def test_a_revision_is_a_new_version_with_a_new_id() -> None:
    llm = mock({ConditionDrafts: [{"conditions": GOOD}], CriticNotes: [OK_NOTES]})
    original = form_conditions(CTX, GAP, GAP_TEXT, "LoRA", llm, now=NOW).frozen[0]
    revised = revise_condition(CTX, original, original.text + " at 7B scale", now=NOW)
    assert revised.version == 2 and revised.condition_id != original.condition_id
    assert revised.condition_id == condition_id(GAP.gap_id, revised.text, 2)
    assert original.text == GOOD[0]["text"]  # the frozen original is untouched


def test_qualifier_coverage_lists_gap_qualifiers_missing_from_every_condition() -> None:
    covered, missing = qualifier_coverage("QLoRA was not tested at 33B and 65B scales with "
                                          "16-bit baselines.",
                                          ["QLoRA matches 16-bit finetuning at 65B"])
    assert "65b" in covered and "16-bit" in covered and "qlora" in covered
    assert missing == ["33b"]


def test_the_critic_comes_from_a_different_provider_than_the_generator(
        tmp_path: Path) -> None:
    drafts = json.dumps({"conditions": GOOD})
    notes = json.dumps(OK_NOTES)
    with FakeOpenAIServer(lambda key, body: (200, chat_response(drafts))) as groq, \
            FakeOpenAIServer(lambda key, body: (200, chat_response(notes))) as other:
        llm = LLMClient([cfg("groq", groq.base_url), cfg("openrouter", other.base_url)],
                        cache=LLMCache(tmp_path / "c"),
                        scheduler=QuotaScheduler(clock=FakeClock()), sleep=lambda s: None)
        result = form_conditions(CTX, GAP, GAP_TEXT, "LoRA", llm, now=NOW)
    assert result.generator == "groq/m" and result.critic == "openrouter/m"
    assert len(groq.requests) == 1 and len(other.requests) == 1


def test_siblings_that_differ_in_a_qualifier_are_not_duplicates() -> None:
    """TH-G02/TH-G04 on dev: conditions that differ only in the component or the scale ask
    for different results; a duplicate asks for nothing its sibling does not."""
    base = "Reports QLoRA fine-tuned {} model performance and shows it matches 16-bit results."
    drafts = [ConditionDraft.model_validate(d(base.format("33B"))),
              ConditionDraft.model_validate(d(base.format("65B"))),
              ConditionDraft.model_validate(d(base.format("33B") + " "))]
    reviews = validate_drafts(drafts, GAP_TEXT)
    assert [r.state for r in reviews] == ["VALIDATED", "VALIDATED", "REJECTED"]
    assert reviews[2].reasons == ["duplicate_of:0"]


def test_a_sibling_that_only_drops_words_is_a_duplicate() -> None:
    longer = d("Reports accuracy of LoRA on MLP layers compared with attention-only LoRA.")
    shorter = d("Reports accuracy of LoRA on MLP layers.")
    reviews = validate_drafts([ConditionDraft.model_validate(longer),
                               ConditionDraft.model_validate(shorter)], GAP_TEXT)
    assert [r.state for r in reviews] == ["VALIDATED", "REJECTED"]


# --- V11: qualifier grounding (D-150) -------------------------------------------------------

from engines.e5_verify.conditions import ungrounded_qualifiers  # noqa: E402

TH_G06_QUOTE = ("In particular, performance is often lowest when models must use information "
                "in the middle of long input contexts.")
TH_G06_SOURCE = ("We analyze language model performance on multi-document question answering "
                 "and key-value retrieval as the position of relevant information changes.")


def test_invented_context_lengths_are_rejected_as_ungrounded() -> None:
    """TH-G06: the generator invented 8k- and 16k-token contexts; neither is in the quote or
    the source text, so both conditions are REJECTED deterministically."""
    drafts = [ConditionDraft.model_validate(d(
        "reports accuracy on a benchmark where the target information appears in the middle "
        "of an 8k-token context and compares it with standard transformer baselines")),
        ConditionDraft.model_validate(d(
            "measures perplexity improvement for predicting middle-section tokens in a "
            "16k-token passage, compared against a model lacking long-range attention")),
        ConditionDraft.model_validate(d(
            "reports accuracy when relevant information is placed in the middle of long input "
            "contexts and compares it with information at the beginning"))]
    reviews = validate_drafts(drafts, TH_G06_QUOTE, grounding_text=TH_G06_QUOTE + " " +
                              TH_G06_SOURCE)
    assert [r.state for r in reviews] == ["REJECTED", "REJECTED", "VALIDATED"]
    assert reviews[0].reasons == ["ungrounded_qualifier:8k"]
    assert reviews[1].reasons == ["ungrounded_qualifier:16k"]


def test_qualifiers_found_in_the_source_text_are_grounded_case_insensitively() -> None:
    source = "QLoRA finetunes 65B models on one 48GB GPU and matches 16-bit finetuning on MMLU."
    assert ungrounded_qualifiers("QLoRA at 65b on MMLU with 16-bit baselines", source) == []
    assert ungrounded_qualifiers("QLoRA at 70B on GSM8K", source) == ["70b", "gsm8k"]


def test_without_grounding_text_the_check_is_not_applied() -> None:
    reviews = validate_drafts([ConditionDraft.model_validate(d(
        "reports accuracy in the middle of an 8k-token context window"))], TH_G06_QUOTE)
    assert reviews[0].state == "VALIDATED"
