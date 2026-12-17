"""Snapshot routing over the 5-domain registry (orchestration/routing.py); fakes, no network."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from engines.e1_idea.domain import DomainLabel
from engines.e2_corpus.build import load_domains
from engines.e2_corpus.idea_snapshot import IdeaSnapshotPlan
from orchestration import routing

AS_OF = date(2026, 12, 1)
REGISTRY = load_domains(Path("data/snapshots/domains.yaml"))


def _plan() -> IdeaSnapshotPlan:
    return IdeaSnapshotPlan("idea-abc", "Idea snapshot: x", ["q1", "q2", "q3", "q4"], "llm",
                            "other")


def row(sid: str, **manifest: Any) -> Any:
    return SimpleNamespace(snapshot_id=sid, manifest={"idea_snapshot": manifest})


def _route(monkeypatch: pytest.MonkeyPatch, *, label: DomainLabel,
           requested_domain: str | None = "nlp", snapshots: dict[str, list[Any]] | None = None,
           sims: dict[str, float] | None = None, override: str | None = None,
           built: list[str] | None = None) -> routing.RouteDecision:
    found = snapshots or {}
    made = built if built is not None else []
    monkeypatch.setattr(routing, "classify_domain", lambda text, descs, llm: label)
    monkeypatch.setattr(routing, "plan_for_idea", lambda ctx, text, llm: _plan())
    monkeypatch.setattr(routing, "snapshot_domain", lambda s, sid: requested_domain)
    monkeypatch.setattr(routing, "_snapshots", lambda s, d, a: found.get(d, []))
    if sims is not None:
        monkeypatch.setattr(routing, "similarities", lambda *a, **k: sims)

    def build(plan: IdeaSnapshotPlan, as_of: date) -> dict[str, Any]:
        made.append(plan.domain)
        return {"snapshot_id": "S-new", "idea_snapshot": {"papers": 60,
                                                         "abstract_only_papers": 49}}

    settings: Any = SimpleNamespace(domains_file=Path("data/snapshots/domains.yaml"),
                                    embedder_query_instruction="")
    return routing.route_snapshot(settings=settings, idea_text="x", as_of=AS_OF,
                                  profile="fast", requested="S-nlp", llm=None, run_id="R-1",
                                  build=build, echo=lambda m: None, override=override,
                                  embed=(lambda texts: []) if sims is not None else None,
                                  registry=REGISTRY)


def test_the_registry_has_five_domains_and_two_are_measured() -> None:
    assert list(REGISTRY) == ["scm", "nlp", "healthcare_medical_ai", "cybersecurity_ml",
                              "iot_edge_smart_energy"]
    assert [d.id for d in REGISTRY.values()] == ["D1", "D2", "D3", "D4", "D5"]
    assert {n for n, d in REGISTRY.items() if d.measured} == {"scm", "nlp"}
    for d in REGISTRY.values():
        assert d.description and d.label and d.evidence_mode in ("full_text", "abstract_only")
    for name in ("healthcare_medical_ai", "cybersecurity_ml", "iot_edge_smart_energy"):
        assert 8 <= len(REGISTRY[name].queries) <= 12 and REGISTRY[name].arxiv_categories
    # the original two keep their queries and sources (their builds are unchanged)
    assert REGISTRY["nlp"].sources == ("openalex", "semantic_scholar")
    assert REGISTRY["nlp"].queries[0] == "retrieval-augmented language model"


@pytest.mark.parametrize("name", list(REGISTRY))
def test_each_confident_label_routes_to_its_domain(monkeypatch: pytest.MonkeyPatch,
                                                   name: str) -> None:
    d = _route(monkeypatch, label=DomainLabel(name, 0.9, "llm"), requested_domain=None,
               snapshots={name: [row(f"S-{name}")]})
    assert (d.domain, d.via) == (name, "e1_label")
    assert d.snapshot_id == (REGISTRY[name].snapshot or f"S-{name}")


def test_a_matching_requested_snapshot_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    d = _route(monkeypatch, label=DomainLabel("nlp", 0.9, "llm"))
    assert (d.snapshot_id, d.rule) == ("S-nlp", "kept")


def test_a_low_confidence_label_falls_back_to_similarity(
        monkeypatch: pytest.MonkeyPatch) -> None:
    d = _route(monkeypatch, label=DomainLabel("scm", 0.3, "llm"), requested_domain=None,
               sims={"cybersecurity_ml": routing.SIM_MIN + 0.05, "scm": 0.1},
               snapshots={"cybersecurity_ml": [row("S-cyber")]})
    assert (d.domain, d.via, d.snapshot_id) == ("cybersecurity_ml", "embedding", "S-cyber")


def test_low_similarity_everywhere_is_other_and_builds_a_topic_snapshot(
        monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[str] = []
    d = _route(monkeypatch, label=DomainLabel("other", 0.8, "llm"),
               sims={n: routing.SIM_MIN - 0.1 for n in REGISTRY}, built=built)
    assert (d.domain, d.via, d.rule, built) == ("other", "embedding", "topic_snapshot_built",
                                                ["idea-abc"])
    assert d.snapshot_id == "S-new" and d.topic


def test_a_domain_without_a_snapshot_uses_the_topic_snapshot(
        monkeypatch: pytest.MonkeyPatch) -> None:
    d = _route(monkeypatch, label=DomainLabel("cybersecurity_ml", 0.9, "llm"),
               requested_domain=None, snapshots={"idea-abc": [row("S-topic")]})
    assert (d.domain, d.via, d.rule, d.snapshot_id) == ("other", "no_snapshot",
                                                        "topic_snapshot_reused", "S-topic")


def test_overrides_skip_the_label(monkeypatch: pytest.MonkeyPatch) -> None:
    d = _route(monkeypatch, label=DomainLabel("nlp", 0.99, "llm"), requested_domain=None,
               override="iot_edge_smart_energy",
               snapshots={"iot_edge_smart_energy": [row("S-iot")]})
    assert (d.domain, d.via, d.snapshot_id) == ("iot_edge_smart_energy", "override", "S-iot")
    t = _route(monkeypatch, label=DomainLabel("nlp", 0.99, "llm"), override="topic",
               snapshots={"idea-abc": [row("S-topic")]})
    assert (t.domain, t.snapshot_id) == ("other", "S-topic")
    with pytest.raises(ValueError):
        _route(monkeypatch, label=DomainLabel("nlp", 0.9, "llm"), override="astrology")


def test_banners_follow_the_measured_flag() -> None:
    text, measured = routing.banner("nlp", REGISTRY)
    assert measured
    assert text == f"Domain: {REGISTRY['nlp'].label} (accuracy measured on gold rows)"
    text, measured = routing.banner("cybersecurity_ml", REGISTRY)
    assert not measured and text == (f"Domain: {REGISTRY['cybersecurity_ml'].label} "
                                     "(UNMEASURED: no gold rows, no accuracy claim)")
    assert routing.banner("idea-5e2636a89f", REGISTRY) == (routing.TOPIC_BANNER, False)
    assert routing.TOPIC_BANNER == ("UNREHEARSED RUN ON A NEW TOPIC SNAPSHOT: no gold rows, "
                                    "no accuracy claim")


def test_similarities_take_the_best_text_per_domain() -> None:
    registry = {k: REGISTRY[k] for k in ("scm", "nlp")}

    def embed(texts: Any) -> list[list[float]]:  # the idea matches one nlp query exactly
        return [[1.0, 0.0] if t in ("idea", "language model calibration") else [0.0, 1.0]
                for t in texts]

    assert routing.similarities("idea", registry, embed) == {"scm": 0.0, "nlp": 1.0}


def test_a_typed_live_idea_is_routed_but_dev_ideas_and_replays_are_not(tmp_path: Path) -> None:
    from api.jobs import JobManager, RunRequest

    seen: list[dict[str, Any]] = []

    def runner(**kw: Any) -> Any:
        seen.append(kw)
        raise RuntimeError("stop here")

    # tmp_path, not a TemporaryDirectory: the heartbeat thread may still write its last line.
    m = JobManager(runner, tmp_path, heartbeat_s=0.01, idea_lookup=lambda i: "text")
    for req in (RunRequest(as_of=AS_OF, idea_text="An idea.", snapshot="S-1", mode="real",
                           domain="cybersecurity_ml"),
                RunRequest(as_of=AS_OF, idea_id="TH-I06", snapshot="S-1", mode="real"),
                RunRequest(as_of=AS_OF, idea_id="TH-I06", snapshot="S-1", mode="offline")):
        job = m.submit(req)
        m._pool.submit(lambda: None).result()  # wait for the one worker
        assert job.status == "failed"
    m._pool.shutdown(wait=True)
    assert [kw.get("auto_snapshot", False) for kw in seen] == [True, False, False]
    assert seen[0]["domain_override"] == "cybersecurity_ml"
