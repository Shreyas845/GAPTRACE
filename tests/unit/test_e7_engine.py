"""E7 engine (Addendum 6 B2): the loop is capped, rejected items go back once with reasons,
the call is private, hypotheses stay labelled, and there is no composite score."""

from datetime import date
from pathlib import Path
from typing import Any

from contracts import IdeaProfile
from contracts.ids import run_id as new_run_id
from core.config import PROFILES
from core.llm import NoProviderAvailable
from engines.common import EngineContext
from engines.e7_feasibility import FeasibilityItems, assess_feasibility
from engines.e7_feasibility.measure import fixture_measurements
from tests.factories import make_evidence_record, prov

IDEA = IdeaProfile(idea_id="I-1", text="Fine-tune a 65B model on my laptop.", claims=[
    {"claim_id": "CL-1", "text": "c1"}, {"claim_id": "CL-2", "text": "c2"}], **prov("e1_idea"))
QUOTE = make_evidence_record().model_copy(update={
    "quote": "We fine-tune a 65B parameter model on a single 48GB GPU.", "quote_verified": True,
    "evidence_type": "METHOD", "rationale": "strength=DEMONSTRATED; claim=CL-1"})


class Scripted:
    def __init__(self, answers: list[dict[str, Any]], fail: bool = False) -> None:
        self.answers, self.fail = list(answers), fail
        self.calls: list[dict[str, Any]] = []

    def structured(self, messages: Any, schema: Any, **kw: Any) -> Any:
        self.calls.append({"content": messages[-1]["content"], **kw})
        if self.fail:
            raise NoProviderAvailable("none")
        value = FeasibilityItems.model_validate(self.answers.pop(0))
        return type("R", (), {"value": value, "provider": "groq", "model": "m"})()


def run(llm: Scripted) -> Any:
    ctx = EngineContext(run_id=new_run_id(), as_of=date(2026, 12, 1), is_mock=False,
                        profile=PROFILES["fast"], corpus_snapshot_id="S-test")
    return assess_feasibility(ctx, IDEA, [QUOTE], fixture_measurements(), llm,  # type: ignore[arg-type]
                              PROFILES["fast"].e7)


def it(id_: str, label: str, text: str, source: str | None = None,
       depends_on: list[str] | None = None, dimension: str = "compute") -> dict[str, Any]:
    return {"id": id_, "dimension": dimension, "label": label, "text": text, "source": source,
            "depends_on": depends_on or []}


def test_accepted_items_need_no_second_round_and_the_rule_adds_weight_memory() -> None:
    llm = Scripted([{"items": [it("i1", "FACT", "QLoRA tunes a 65B model on one 48GB GPU.", "q1"),
                               it("i2", "HYPOTHESIS", "Data may be scarce.", dimension="data")]}])
    out = run(llm)
    assert len(llm.calls) == 1 and all(c["sensitivity"] == "private" for c in llm.calls)
    labels = {i.id: (i.label, i.origin) for i in out.items}
    assert labels["i1"] == ("FACT", "llm") and labels["i2"] == ("HYPOTHESIS", "llm")
    assert labels["r-i1"] == ("CONCLUSION", "rule")
    ratings = out.profiles[0].ratings
    assert set(ratings) == {"data", "compute", "methods", "time", "risk"}
    assert ratings["compute"].rating == "SUPPORTED_BY_FACTS"
    assert ratings["data"].rating == "HYPOTHESIS_ONLY"
    assert out.profiles[0].evidence_ids == [QUOTE.evidence_id]
    assert len(out.profiles) == 2 and "whole idea" in ratings["time"].rationale


def test_rejected_items_are_sent_back_once_then_the_loop_stops() -> None:
    first = {"items": [it("i1", "FACT", "Training takes 12 hours.", "q1")]}
    second = {"items": [it("i1", "FACT", "Training still takes 12 hours.", "q1")]}
    llm = Scripted([first, second, {"items": []}])
    out = run(llm)
    assert len(llm.calls) == 2  # max_rounds = 2
    assert "rejected: number_not_in_source" in llm.calls[1]["content"]
    final = {i.id: i for i in out.items}
    assert final["i1"].label == "HYPOTHESIS" and final["i1"].reason == "number_not_in_source"
    assert out.details["rounds"] == 2


def test_a_failed_call_leaves_every_dimension_not_assessed() -> None:
    out = run(Scripted([], fail=True))
    assert out.failures and out.items == []
    assert {r.rating for r in out.profiles[0].ratings.values()} == {"NOT_ASSESSED"}


def test_free_disk_is_a_stable_lower_bound(tmp_path: Path) -> None:
    import shutil

    from engines.e7_feasibility.measure import measure_hardware

    m = measure_hardware(tmp_path)["m:disk_free_gb"]
    free = shutil.disk_usage(tmp_path).free / 2**30
    assert int(m["value"]) % 50 == 0 and int(m["value"]) <= free < int(m["value"]) + 50
    assert m["unit"] == "GB or more"
