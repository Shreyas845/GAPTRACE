"""E6 engine (Addendum 6 B1): quotes are verified before they count, papers after the as_of
are never read, a failed call gives UNDETERMINED (never NONE_FOUND_IN_SCOPE), and the call
is private. A scripted LLM stands in for the provider; no network."""

from datetime import date
from typing import Any

from adapters.mocks import MockReranker
from adapters.nli import NLIScores
from contracts import Chunk, ClaimAssessment, IdeaProfile, PaperRecord, PaperRole
from contracts.ids import run_id as new_run_id
from core.config import PROFILES
from core.llm import NoProviderAvailable
from engines.common import EngineContext
from engines.e6_align import (
    UNDETERMINED_PREFIX,
    AnticipationAnswer,
    PriorArt,
    SecondOpinionAnswer,
    assess_claims,
    internal_label,
)
from tests.factories import make_closure_condition, make_evidence_record, make_gap_object, prov

AS_OF = date(2024, 1, 1)
TEXT = ("We fine-tune a 4-bit quantized model with low-rank adapters on a single GPU. "
        "Results match 16-bit fine-tuning on every benchmark we report.")


class ScriptedLLM:
    """Anticipation calls answer from `answer`; second-opinion calls from `opinion` (None
    fails that call)."""

    def __init__(self, answer: dict[str, Any] | None = None, fail: bool = False,
                 opinion: str | None = "full") -> None:
        self.answer, self.fail, self.opinion = answer, fail, opinion
        self.calls: list[dict[str, Any]] = []
        self.opinion_calls: list[dict[str, Any]] = []

    def structured(self, messages: Any, schema: Any, **kw: Any) -> Any:
        if schema is SecondOpinionAnswer:
            self.opinion_calls.append({"content": messages[-1]["content"], **kw})
            if self.opinion is None:
                raise NoProviderAvailable("No provider answered (groq: every key retired)")
            value: Any = SecondOpinionAnswer.model_validate({"verdict": self.opinion,
                                                             "difference": "d"})
            return type("R", (), {"value": value, "provider": "groq", "model": "m"})()
        self.calls.append({"content": messages[-1]["content"], **kw})
        if self.fail:
            raise NoProviderAvailable("No provider answered (groq: every key rate-limited)")
        value = AnticipationAnswer.model_validate(self.answer or {})
        return type("R", (), {"value": value, "provider": "groq", "model": "m"})()


class FixedNLI:
    def __init__(self, entailment: float) -> None:
        self.entailment = entailment

    def predict(self, pairs: Any) -> list[Any]:
        return [NLIScores(self.entailment, 1.0 - self.entailment, 0.0) for _ in pairs]


def paper(pid: str, available: date) -> PaperRecord:
    return PaperRecord(paper_id=pid, title=f"Paper {pid}", first_version_date=available,
                       **prov("e2_corpus"))


def chunk(pid: str, text: str = TEXT) -> Chunk:
    return Chunk(chunk_id=f"C-{pid}", document_id=f"D-{pid}", paper_id=pid, section="Intro",
                 page_start=1, page_end=1, char_start=0, char_end=len(text), text=text,
                 chunker_version="t", **prov("e2_corpus"))


PAPERS = {f"P-{i}": paper(f"P-{i}", date(2023, 5, i)) for i in range(1, 7)}
PAPERS["P-late"] = paper("P-late", date(2024, 6, 1))
CHUNKS = {pid: [chunk(pid)] for pid in PAPERS}
CHUNKS["P-late"] = [chunk("P-late", "LATE TEXT that must never be sent to the model.")]
ROLES = [PaperRole(paper_id=p, role="COMPETITOR", reason="discovery", **prov("e2_corpus"))
         for p in PAPERS]
PRIOR = PriorArt(chunks_of=lambda p: CHUNKS[p], text_of=lambda d: CHUNKS[d[2:]][0].text,
                 available_of=lambda p: PAPERS[p].first_version_date, full_text_of=lambda p: True)
IDEA = IdeaProfile(idea_id="I-1", text="idea", claims=[
    {"claim_id": "CL-1", "text": "Fine-tune a 4-bit model with low-rank adapters on one GPU.",
     "facets": ["4-bit quantization", "low-rank adapters"]}], **prov("e1_idea"))


def run(llm: ScriptedLLM, nli: Any = None, **kw: Any) -> Any:
    ctx = EngineContext(run_id=new_run_id(), as_of=AS_OF, is_mock=False,
                        profile=PROFILES["fast"], corpus_snapshot_id="S-test")
    gap = make_gap_object()
    cond = make_closure_condition()
    return assess_claims(ctx, IDEA, [gap], [cond], [], PAPERS, ROLES, [],
                         {"E-0000000000000001": make_evidence_record()}, PRIOR,
                         llm, nli or FixedNLI(0.95), MockReranker(), PROFILES["fast"].e6,  # type: ignore[arg-type]
                         **kw)


def item(quote: str = "We fine-tune a 4-bit quantized model with low-rank adapters on a "
                      "single GPU.", **kw: Any) -> dict[str, Any]:
    return {"passage_id": "p1", "quote": quote, "overlap": "full",
            "facets_covered": ["4-bit quantization", "low-rank adapters"],
            "strength": "DEMONSTRATED", **kw}


def test_a_verified_full_overlap_anticipates_and_cites_its_quote() -> None:
    out = run(ScriptedLLM({"items": [item()], "gap_links": [
        {"gap_id": "g1", "relation": "direct", "condition_ids": ["c1"]}]}))
    record: ClaimAssessment = out.claims[0]
    assert record.anticipation == "ANTICIPATED" and len(record.anticipating_paper_ids) == 1
    assert record.gap_alignment == "DIRECT"
    assert record.aligned_condition_ids == ["K-0000000000000001"]  # alias c1 mapped back
    assert record.gap_outcome == "UNANCHORED"  # the gap has no verdict in this run
    assert not record.producer.endswith("-stub") and record.is_mock is False
    assert [e.quote_verified for e in out.evidence] == [True]
    detail = out.details[0]
    assert detail["label"] == "ANTICIPATED" and detail["evidence"][0]["quote"] in TEXT


def test_an_unverifiable_quote_is_dropped_and_never_anticipates() -> None:
    out = run(ScriptedLLM({"items": [item(quote="A sentence that is not in the paper at all.")]}))
    assert out.claims[0].anticipation == "NONE_FOUND_IN_SCOPE"  # 6 dated full-text papers
    assert internal_label(out.claims[0]) == "NONE_FOUND_IN_SCOPE"
    assert out.evidence == [] and out.details[0]["quotes"]["dropped_unverified"] == 1


def test_papers_after_the_as_of_are_never_sent_to_the_model() -> None:
    llm = ScriptedLLM({"items": []})
    out = run(llm)
    assert "LATE TEXT" not in llm.calls[0]["content"]
    assert out.details[0]["coverage"]["excluded_after_as_of"] == 1
    assert "P-late" not in out.claims[0].closest_work_ids


def test_a_failed_call_is_undetermined_not_none_found() -> None:
    out = run(ScriptedLLM(fail=True))
    record = out.claims[0]
    assert internal_label(record) == "UNDETERMINED"
    assert record.anticipation == "NONE_FOUND_IN_SCOPE"  # the frozen contract value (D-163)
    assert (record.search_scope or "").startswith(UNDETERMINED_PREFIX + "extraction_failed")
    assert out.failures and record.gap_alignment == "NONE_FOUND"


def test_the_call_is_private() -> None:
    llm = ScriptedLLM({"items": []})
    run(llm)
    assert llm.calls and all(c["sensitivity"] == "private" for c in llm.calls)


class PerCallLLM(ScriptedLLM):
    """Answers each call from its own script; a None entry fails that call."""

    def __init__(self, answers: list[dict[str, Any] | None]) -> None:
        super().__init__()
        self.answers = answers

    def structured(self, messages: Any, schema: Any, **kw: Any) -> Any:
        if schema is not SecondOpinionAnswer:
            self.answer = self.answers[len(self.calls)]
            self.fail = self.answer is None
        return super().structured(messages, schema, **kw)


def test_passages_are_sent_in_size_bounded_batches_with_global_ids() -> None:
    # A budget that fits two passages (plus the gap list) per call: six passages, three calls.
    from engines.e6_align import _gap_payload

    gaps_chars = len(_gap_payload([make_gap_object()], [make_closure_condition()],
                                  {"E-0000000000000001": make_evidence_record()})[0])
    llm = PerCallLLM([{"items": []}, {"items": []},
                      {"items": [item(passage_id="p5")],
                       "gap_links": [{"gap_id": "g1", "relation": "enabling"}]}])
    out = run(llm, batch_chars=gaps_chars + 2 * len(TEXT) + 10)
    assert len(llm.calls) == 3 and len(llm.opinion_calls) == 1 and out.llm_calls == 4
    assert all(c["max_tokens"] <= 2500 for c in llm.calls)
    assert '"p5"' in llm.calls[2]["content"] and '"p1"' not in llm.calls[2]["content"]
    assert internal_label(out.claims[0]) == "ANTICIPATED"  # p5 maps to its own passage
    assert out.claims[0].gap_alignment == "ENABLING" and not out.failures


def test_one_failed_batch_keeps_the_others_and_blocks_none_found() -> None:
    from engines.e6_align import _gap_payload

    gaps_chars = len(_gap_payload([make_gap_object()], [make_closure_condition()],
                                  {"E-0000000000000001": make_evidence_record()})[0])
    llm = PerCallLLM([None, {"items": []}, {"items": []}])
    out = run(llm, batch_chars=gaps_chars + 2 * len(TEXT) + 10)
    assert len(llm.calls) == 3 and len(out.failures) == 1
    assert internal_label(out.claims[0]) == "UNDETERMINED"  # never NONE_FOUND_IN_SCOPE



# e6-rules-2 (D-183): the second opinion.

def test_a_disagreeing_second_opinion_keeps_the_claim_partial() -> None:
    llm = ScriptedLLM({"items": [item()]}, opinion="partial")
    out = run(llm)
    assert internal_label(out.claims[0]) == "PARTIALLY_ANTICIPATED"
    assert out.details[0]["second_opinions"][0]["verdict"] == "partial"
    assert "second_opinion_disagreement" in out.details[0]["reason_codes"]


def test_the_second_opinion_is_private_and_only_asked_for_would_be_anticipated() -> None:
    llm = ScriptedLLM({"items": [item()]})
    run(llm)
    assert len(llm.opinion_calls) == 1
    assert all(c["sensitivity"] == "private" for c in llm.opinion_calls)
    partial_only = ScriptedLLM({"items": [item(overlap="partial")]})
    run(partial_only)
    low_nli = ScriptedLLM({"items": [item()]})
    run(low_nli, nli=FixedNLI(0.2))
    assert partial_only.opinion_calls == [] and low_nli.opinion_calls == []


def test_a_failed_second_opinion_never_anticipates() -> None:
    out = run(ScriptedLLM({"items": [item()]}, opinion=None))
    assert internal_label(out.claims[0]) == "PARTIALLY_ANTICIPATED"
    assert "second_opinion_missing" in out.details[0]["reason_codes"]
    assert out.details[0]["second_opinions"][0]["verdict"] is None
