"""Snapshot routing for typed ideas: search the corpus the idea belongs to.

The registry (data/snapshots/domains.yaml) lists five domains: two measured (scm, nlp: dev gold
rows exist) and three unmeasured. A routed run chooses its snapshot before the workflow starts,
by a fixed rule (docs/DOMAIN_EXPANSION_LOG.md, Phase 3):

1. Override (UI or CLI): a registry domain name, or "topic", is used as given.
2. E1 domain label (prompt e1_domain/v1): a registry domain with confidence >= LABEL_MIN.
3. Otherwise the embedding fallback: cosine similarity between the idea and each domain's
   description and seed queries (the snapshot embedder, max over the domain's texts); the best
   domain if its similarity is >= SIM_MIN, else "other".
4. A domain uses its pinned snapshot (registry `snapshot`) or its newest snapshot on or before
   the as-of date. "other", or a domain with no snapshot yet, uses this idea's topic snapshot
   (`idea-<hash>`), built first if none exists.

Routing never assigns a status; it chooses what is searched. The decision, with the label, its
confidence and the similarities, is written to the run summary, and the report and the UI print
one banner line for it (`banner`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from core.config.profiles import PROFILES
from core.config.settings import Settings
from core.db.models import SnapshotRow
from core.db.session import make_engine
from engines.common import EngineContext
from engines.e1_idea.domain import OTHER, DomainLabel, classify_domain
from engines.e2_corpus.build import DomainSpec, load_domains
from engines.e2_corpus.idea_snapshot import IdeaSnapshotPlan, plan_for_idea

ROUTER_VERSION = "router-2"
LABEL_MIN = 0.6     # E1 label confidence needed to route without the embedding fallback
# Embedding fallback threshold, set by eye from scripts/calibrate_router.py output
# (runs/eval_scope/router_calibration.json): see docs/DOMAIN_EXPANSION_LOG.md, Phase 3.
SIM_MIN = 0.55   # in-domain probes 0.5893-0.8721, outside probes 0.3466-0.5186
TOPIC = "topic"
AUTO = "auto"

MEASURED_BANNER = "Domain: {label} (accuracy measured on gold rows)"
UNMEASURED_BANNER = "Domain: {label} (UNMEASURED: no gold rows, no accuracy claim)"
TOPIC_BANNER = "UNREHEARSED RUN ON A NEW TOPIC SNAPSHOT: no gold rows, no accuracy claim"
UNMEASURED_BASIS = ("UNMEASURED DOMAIN: method is general; accuracy measured only on the "
                    "original 2 domains")


@dataclass
class RouteDecision:
    snapshot_id: str
    requested: str | None
    domain: str                     # a registry domain name, or "other"
    # override, e1_label, embedding, no_snapshot (domain without a snapshot: topic used)
    via: str
    # kept, domain_snapshot, topic_snapshot_reused or topic_snapshot_built
    rule: str
    reason: str
    e1_label: dict[str, Any] = field(default_factory=dict)
    similarities: dict[str, float] = field(default_factory=dict)
    topic_domain: str | None = None
    built: bool = False
    manifest_summary: dict[str, Any] = field(default_factory=dict)
    router_version: str = ROUTER_VERSION

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def topic(self) -> bool:
        return self.rule.startswith("topic_snapshot")


def banner(domain: str | None, registry: Mapping[str, DomainSpec]) -> tuple[str, bool]:
    """The one banner line for a snapshot's domain and whether that domain is measured.
    Registry domains say measured or UNMEASURED; anything else is a topic snapshot."""
    spec = registry.get(domain or "")
    if spec is None:
        return TOPIC_BANNER, False
    template = MEASURED_BANNER if spec.measured else UNMEASURED_BANNER
    return template.format(label=spec.label), spec.measured


def _snapshots(settings: Settings, domain: str, as_of: date) -> list[SnapshotRow]:
    engine = make_engine(settings.database_url)
    with Session(engine) as session:
        return list(session.scalars(
            select(SnapshotRow).where(SnapshotRow.domain == domain,
                                      SnapshotRow.snapshot_as_of <= as_of)
            .order_by(SnapshotRow.snapshot_as_of.desc(), SnapshotRow.created_at.desc())))


def snapshot_domain(settings: Settings, snapshot_id: str | None) -> str | None:
    if not snapshot_id:
        return None
    engine = make_engine(settings.database_url)
    with Session(engine) as session:
        row = session.get(SnapshotRow, snapshot_id)
        return row.domain if row else None


def _summary(row: SnapshotRow) -> dict[str, Any]:
    info = (row.manifest or {}).get("idea_snapshot", {})
    return {k: info.get(k) for k in ("papers", "full_text_papers", "abstract_only_papers",
                                     "queries", "sources_used")}


def similarities(idea_text: str, registry: Mapping[str, DomainSpec],
                 embed: Callable[[Sequence[str]], Sequence[Sequence[float]]],
                 instruction: str = "") -> dict[str, float]:
    """Max cosine similarity of the idea to each domain's description and seed queries
    (normalised embeddings, so the dot product)."""
    names = list(registry)
    texts: list[tuple[str, str]] = []
    for name in names:
        spec = registry[name]
        texts += [(name, f"{spec.label}. {spec.description}")]
        texts += [(name, q) for q in spec.queries]
    vectors = embed([instruction + idea_text] + [t for _, t in texts])
    idea_vec, rest = vectors[0], vectors[1:]
    best: dict[str, float] = {}
    for (name, _), vec in zip(texts, rest, strict=True):
        score = sum(a * b for a, b in zip(idea_vec, vec, strict=True))
        best[name] = max(best.get(name, -1.0), score)
    return {n: round(best[n], 4) for n in names}


def choose_domain(label: DomainLabel, sims: Callable[[], dict[str, float]],
                  registry: Mapping[str, DomainSpec],
                  override: str | None) -> tuple[str, str, dict[str, float]]:
    """(domain or "other", via, similarities). `sims` is called only when needed."""
    if override and override != AUTO:
        return (OTHER if override == TOPIC else override), "override", {}
    if label.domain in registry and label.confidence >= LABEL_MIN:
        return label.domain, "e1_label", {}
    scores = sims()
    if scores:
        name = max(scores, key=lambda n: (scores[n], n))
        if scores[name] >= SIM_MIN:
            return name, "embedding", scores
    return OTHER, "embedding", scores


def route_snapshot(*, settings: Settings, idea_text: str, as_of: date, profile: str,
                   requested: str | None, llm: Any, run_id: str,
                   build: Callable[[IdeaSnapshotPlan, date], dict[str, Any]],
                   echo: Callable[[str], None] = print,
                   stage: Callable[[str], None] | None = None,
                   override: str | None = None,
                   embed: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
                   registry: Mapping[str, DomainSpec] | None = None) -> RouteDecision:
    registry = registry if registry is not None else load_domains(settings.domains_file)
    if override and override not in (AUTO, TOPIC) and override not in registry:
        raise ValueError(f"unknown domain override {override!r}")
    label = (classify_domain(idea_text, {n: s.description or s.label
                                         for n, s in registry.items()}, llm)
             if not override or override == AUTO else DomainLabel(OTHER, 0.0, "skipped"))

    def sims() -> dict[str, float]:
        if embed is None:
            return {}
        return similarities(idea_text, registry, embed, settings.embedder_query_instruction)

    domain, via, scores = choose_domain(label, sims, registry, override)
    e1 = {"domain": label.domain, "confidence": label.confidence, "method": label.method,
          "reason": label.reason}
    requested_domain = snapshot_domain(settings, requested)

    if domain != OTHER:
        spec = registry[domain]
        pinned = spec.snapshot
        if requested and requested_domain == domain:
            return RouteDecision(requested, requested, domain, via, "kept",
                                 f"{domain} matches the requested snapshot", e1, scores)
        rows = _snapshots(settings, domain, as_of)
        sid = pinned or (rows[0].snapshot_id if rows else None)
        if sid:
            echo(f"Routing: {domain} ({via}); using snapshot {sid}")
            return RouteDecision(sid, requested, domain, via, "domain_snapshot",
                                 f"{domain} ({via}); requested snapshot is "
                                 f"{requested_domain or 'none'}", e1, scores)
        echo(f"Routing: {domain} ({via}) has no snapshot on or before {as_of}; using a topic "
             "snapshot instead")
        via = "no_snapshot"

    ctx = EngineContext(run_id=run_id, as_of=as_of, is_mock=False, profile=PROFILES[profile],
                        corpus_snapshot_id=requested or "none")
    plan = plan_for_idea(ctx, idea_text, llm)
    rows = _snapshots(settings, plan.domain, as_of)
    if rows:
        echo(f"Routing: outside the registry domains ({via}); reusing topic snapshot "
             f"{rows[0].snapshot_id}")
        return RouteDecision(rows[0].snapshot_id, requested, OTHER, via,
                             "topic_snapshot_reused", "topic snapshot exists", e1, scores,
                             plan.domain, False, _summary(rows[0]))
    echo(f"Routing: outside the registry domains ({via}); building a topic snapshot from "
         f"{len(plan.queries)} queries (OpenAlex, Semantic Scholar, arXiv; this takes "
         "several minutes)")
    if stage:
        stage("e2_corpus")
    manifest = build(plan, as_of)
    if stage:
        stage("e1_idea")
    info = manifest.get("idea_snapshot", {})
    summary = {k: info.get(k) for k in ("papers", "full_text_papers", "abstract_only_papers",
                                        "queries", "sources_used")}
    return RouteDecision(manifest["snapshot_id"], requested, OTHER, via, "topic_snapshot_built",
                         "topic snapshot built", e1, scores, plan.domain, True, summary)


__all__ = ["AUTO", "LABEL_MIN", "ROUTER_VERSION", "SIM_MIN", "TOPIC", "TOPIC_BANNER",
           "UNMEASURED_BASIS", "RouteDecision", "banner", "choose_domain", "route_snapshot",
           "similarities", "snapshot_domain"]
