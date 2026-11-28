"""Addendum 6 0.5: the workflow verifies each gap on its gap pool (the same find-or-build
path as verify-gap), and a pool failure leaves the gap incomplete. Mocks only, no network
and no database."""

import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from contracts import GapVerdict, RunContext
from contracts.ids import run_id as new_run_id
from core.config import PROFILES, config_hash, get_settings
from core.provenance import producer_name, stamp
from engines.e5_verify import verify as e5_assess
from engines.e5_verify.rules import CoverageRecord
from orchestration import verification
from orchestration.deps import EngineDeps, build_mock_deps
from orchestration.graph import build_graph
from orchestration.verification import GraphPools, PoolAssessment, PoolBuildFailed
from tests.factories import make_paper_record

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class FakePools:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, str, list[str]]] = []

    def pool_id(self, ctx: Any, gap: Any, source: Any, frozen: Any) -> str:
        return f"GP-{gap.gap_id[-6:]}"

    def papers(self, paper_ids: Any) -> dict[str, Any]:
        return {}

    def assess(self, ctx: Any, gap: Any, source: Any, frozen: Any, llm: Any,
               nli: Any) -> PoolAssessment:
        self.calls.append((gap.gap_id, source.paper_id, [c.condition_id for c in frozen]))
        if self.fail:
            raise PoolBuildFailed("HttpError: offline")
        coverage = CoverageRecord(full_text_papers=0, passages_per_condition={},
                                  sources_used=0, affecting_skips=[])
        a = e5_assess.assess_gap(ctx, gap, frozen, {}, coverage, source.title,
                                 lambda pid: None, llm, nli, PROFILES["fast"].e5)
        return PoolAssessment(a, self.pool_id(ctx, gap, source, frozen), 1,
                              {"full_text_papers": 0}, [])


def deps_with(pools: Any) -> EngineDeps:
    settings = get_settings()
    deps = build_mock_deps(settings, PROFILES["fast"], FIXTURES / "papers")
    return replace(deps, pools=pools)


def invoke(deps: EngineDeps, until: str | None = None) -> dict[str, Any]:
    rid = new_run_id()
    run = RunContext(as_of_date=date(2026, 12, 1), corpus_snapshot_id=deps.retriever.snapshot_id,
                     config_hash=config_hash(get_settings()),
                     **stamp(run_id=rid, is_mock=True, producer=producer_name("test", "0")))
    text = (FIXTURES / "idea_rag.txt").read_text(encoding="utf-8")
    result: dict[str, Any] = build_graph(deps, until=until).invoke(
        {"run": run, "idea_text": text, "records": [run]}, config={"recursion_limit": 50})
    return result


def test_each_gap_is_verified_on_its_pool_and_widening_is_not_repeated() -> None:
    pools = FakePools()
    final = invoke(deps_with(pools))
    gap_ids = {g.gap_id for g in final["gaps"]}
    assert gap_ids and {c[0] for c in pools.calls} == gap_ids  # once per gap, round 0 only
    assert len(pools.calls) == len(gap_ids)
    for gap_id, source_id, cond_ids in pools.calls:
        gap = next(g for g in final["gaps"] if g.gap_id == gap_id)
        assert source_id == gap.source_paper_ids[0]
        assert sorted(cond_ids) == sorted(c.condition_id for c in final["conditions"]
                                          if c.gap_id == gap_id)
    verdicts = [r for r in final["records"] if isinstance(r, GapVerdict)]
    assert verdicts and all(v.status == "UNDETERMINED" for v in verdicts)
    assert final["closure_round"] == 0  # no snapshot retry loop on top of pool widening
    for v in verdicts:
        notes = json.loads(v.coverage_notes or "{}")
        assert notes["pool_id"] == f"GP-{v.gap_id[-6:]}" and v.search_rounds == 1


def test_a_pool_failure_leaves_the_gap_incomplete_without_a_verdict() -> None:
    final = invoke(deps_with(FakePools(fail=True)))
    assert final["gaps"]
    assert not [r for r in final["records"] if isinstance(r, GapVerdict)]
    assert set(final["incomplete_gaps"]) == {g.gap_id for g in final["gaps"]}
    assert all(m.startswith("pool: HttpError") for m in final["incomplete_gaps"].values())


def test_until_e5_form_stops_before_closure_retrieval() -> None:
    pools = FakePools()
    final = invoke(deps_with(pools), until="e5_form")
    assert final["gaps"] and final["conditions"]
    assert pools.calls == [] and "closure_round" not in final and "report" not in final


def test_without_pools_the_snapshot_retry_loop_is_unchanged() -> None:
    final = invoke(deps_with(None))
    assert final["closure_round"] >= 1  # mock verdicts are UNDETERMINED, so it retries


def test_pool_t0_prefers_the_gap_then_the_source_dates() -> None:
    gp = GraphPools(svc=None, reranker=None)  # type: ignore[arg-type]
    gap = type("G", (), {"t0": date(2021, 5, 1), "gap_id": "g"})()
    src = make_paper_record().model_copy(update={"first_version_date": date(2020, 1, 2)})
    assert gp.source_t0(gap, src) == date(2021, 5, 1)
    gap.t0 = None
    assert gp.source_t0(gap, src) == date(2020, 1, 2)
    src = src.model_copy(update={"first_version_date": None, "published_date": None})
    with pytest.raises(PoolBuildFailed):
        gp.source_t0(gap, src)


def test_ensure_gap_pool_reuses_a_stored_pool_before_building(
        monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[Any] = []
    monkeypatch.setattr(verification, "find_pool", lambda *a: "GP-stored")
    monkeypatch.setattr(verification, "build_gap_pool", lambda *a: built.append(a))
    svc = type("S", (), {"engine": None, "profile": PROFILES["fast"]})()
    gap = type("G", (), {"gap_id": "GAP-1"})()
    assert verification.ensure_gap_pool(svc, None, gap, None, date(2020, 1, 1), [],  # type: ignore[arg-type]
                                        date(2024, 1, 1)) == "GP-stored"
    assert built == []
