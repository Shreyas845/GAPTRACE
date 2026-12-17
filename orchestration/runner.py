"""Run the workflow once and record it (DECISIONS D-060): run folder, summary, database."""

import hashlib
import json
import os
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from contracts import BaseContract, GapVerdict, IdeaProfile, Report, RunContext
from contracts.ids import run_id as new_run_id
from core.config import PROFILES, Settings, config_hash, get_settings
from core.db import make_engine, repository
from core.db.models import AssessmentDetailRow
from core.logging import configure_logging, get_logger, log_event, run_context
from core.provenance import producer_name, stamp, utc_now
from engines import e1_idea, e8_report
from orchestration.deps import build_mock_deps, build_snapshot_deps
from orchestration.graph import build_graph, latest_verdicts

ORCHESTRATOR = "orchestrator"
ORCHESTRATOR_VERSION = "0.1.0"
RECURSION_LIMIT = 50

logger = get_logger("runner")


@dataclass
class RunOutcome:
    run_id: str
    run_dir: Path
    records: list[BaseContract]
    idea: IdeaProfile
    report: Report
    final_verdicts: list[GapVerdict]
    export_allowed: bool
    export_message: str
    summary: dict[str, Any]
    stored_in_db: bool


def write_run_folder(run_dir: Path, records: list[BaseContract], summary: dict[str, Any]) -> None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[type(record).__name__].append(record.model_dump(mode="json"))
    contracts_dir = run_dir / "contracts"
    contracts_dir.mkdir(parents=True, exist_ok=True)
    for name, objects in sorted(grouped.items()):
        (contracts_dir / f"{name}.json").write_text(
            json.dumps(objects, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding="utf-8")


def detail_rows(run_id: str, is_mock: bool, details: list[dict[str, Any]]
                ) -> list[dict[str, Any]]:
    """E6 and E7 internal records for the append-only assessment_details table."""
    rows = []
    for d in details:
        subject = str(d.get("claim_id") or d.get("subject_id"))
        did = "AD-" + hashlib.sha256(json.dumps([d["engine"], subject, run_id]).encode()
                                     ).hexdigest()[:16]
        rows.append({"detail_id": did, "engine": d["engine"], "subject_id": subject,
                     "label": d.get("label"), "rules_version": d.get("rules_version"),
                     "details": json.loads(json.dumps(d, default=str)), "created_at": utc_now(),
                     "run_id": run_id, "is_mock": is_mock})
    return rows


def store_run(database_url: str, records: list[BaseContract], summary: dict[str, Any],
              details: list[dict[str, Any]] | None = None) -> int:
    folded = set((summary.get("e4") or {}).get("case_folded_ids") or [])
    engine = make_engine(database_url)
    try:
        with Session(engine) as session, session.begin():
            inserted = repository.insert_many(session, records, row_extras=lambda r: (
                {"case_folded": r.evidence_id in folded}  # type: ignore[attr-defined]
                if type(r).__name__ == "EvidenceRecord" else {}))
            rows = detail_rows(summary["run_id"], bool(summary["is_mock"]), details or [])
            if rows:
                session.execute(pg_insert(AssessmentDetailRow).values(rows)
                                .on_conflict_do_nothing())
            repository.save_run_summary(
                session, run_id=summary["run_id"],
                started_at=datetime.fromisoformat(summary["started_at"]),
                finished_at=datetime.fromisoformat(summary["finished_at"]),
                status="finished", summary=summary)
        return inserted
    finally:
        engine.dispose()


def prompt_versions(usage: list[dict[str, Any]]) -> dict[str, str]:
    """Every prompt this run sent, as name -> version+sha (from the usage records)."""
    out: dict[str, str] = {}
    for u in usage:
        if u.get("prompt_name"):
            out[u["prompt_name"]] = f"{u.get('prompt_version')}+{str(u.get('prompt_sha256'))[:12]}"
    return dict(sorted(out.items()))


def llm_model_ids(usage: list[dict[str, Any]]) -> list[str]:
    """provider/model of every model that answered (skipped providers have no model)."""
    return sorted({f"{u['provider']}/{u['model']}" for u in usage
                   if u.get("model") and not u.get("skipped") and not u.get("failed")})


def llm_call_counts(usage: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Per provider: calls sent, cache hits and tokens; skipped providers are not calls."""
    out: dict[str, dict[str, int]] = {}
    for u in usage:
        if "skipped" in u or "model" not in u:
            continue
        row = out.setdefault(u["provider"], {"calls": 0, "cache_hits": 0, "failed": 0,
                                             "tokens": 0})
        if u.get("failed"):
            row["failed"] += 1
            continue
        row["calls"] += 1
        row["cache_hits"] += int(bool(u.get("cached")))
        row["tokens"] += int(u.get("total_tokens") or 0)
    return dict(sorted(out.items()))


class RunStopped(RuntimeError):
    """The run was stopped between nodes (timeout or cancel); nothing was stored."""


def stream_graph(graph: Any, state: dict[str, Any], progress: Callable[[str], None] | None,
                 should_stop: Callable[[], bool] | None) -> dict[str, Any]:
    final: dict[str, Any] = state
    for mode, chunk in graph.stream(state, config={"recursion_limit": RECURSION_LIMIT},
                                    stream_mode=["updates", "values"]):
        if mode == "values":
            final = chunk
            continue
        for node in chunk:
            if progress:
                progress(node)
        if should_stop and should_stop():
            raise RunStopped("stopped between workflow steps (timeout or cancel)")
    return final


# Idea-mode guards (docs/DOMAIN_EXPANSION_LOG.md, Phase 4): scope banner and fact relevance
# (b: V11 condition grounding, c: gap specificity filter, e: facts relevant to the idea).
IDEA_MODE_GUARDS = "idea-guards-1"


def _domain_info(settings: Settings, snapshot_id: str | None) -> dict[str, Any] | None:
    """The snapshot's domain, whether it is measured, and its one banner line; None for mock
    runs or when the database cannot say."""
    if not snapshot_id:
        return None
    from engines.e2_corpus.build import load_domains
    from orchestration.routing import banner, snapshot_domain

    try:
        domain = snapshot_domain(settings, snapshot_id)
    except Exception:  # noqa: BLE001 - the banner is informative; a failure leaves it out
        return None
    registry = load_domains(settings.domains_file)
    text, measured = banner(domain, registry)
    spec = registry.get(domain or "")
    return {"domain": domain, "domain_id": spec.id if spec else None, "measured": measured,
            "banner": text, "evidence": _snapshot_evidence(settings, snapshot_id)}


def _snapshot_evidence(settings: Settings, snapshot_id: str) -> str | None:
    """The full-text and abstract-only counts a domain or topic snapshot's manifest records
    (read from the file, never estimated); None when the manifest has none."""
    import json

    path = settings.snapshots_dir / snapshot_id / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    info = manifest.get("domain_snapshot") or manifest.get("idea_snapshot")
    if not info or not info.get("papers"):
        return None
    return (f"Snapshot evidence: {info['papers']} papers, {info.get('full_text_papers', 0)} "
            f"with full text, {info.get('abstract_only_papers', 0)} abstract-only "
            f"(their quotes are checked against the abstract only)"
            + ("; PDF fetching stopped at its time budget (partial)"
               if info.get("status") == "partial" else "") + ".")


def _build_topic_snapshot(settings: Settings, profile: str, run_id: str, plan: Any, as_of: date,
                          echo: Callable[[str], None] | None) -> dict[str, Any]:
    from engines.e2_corpus.idea_snapshot import build_snapshot_for_idea
    from orchestration.services import make_build_services

    svc = make_build_services(settings, PROFILES[profile], run_id=run_id, echo=echo or print)
    return build_snapshot_for_idea(svc, plan, as_of)


def run_pipeline(*, idea_text: str, as_of: date, profile: str, runs_dir: Path | None = None,
                 mock_corpus_dir: Path | None = None, store_db: bool = True,
                 snapshot_id: str | None = None, real_llm: bool = False,
                 max_calls: int | None = None, idea_id: str | None = None,
                 settings: Settings | None = None,
                 echo: Callable[[str], None] | None = None,
                 progress: Callable[[str], None] | None = None,
                 should_stop: Callable[[], bool] | None = None,
                 offline: bool = False, run_id: str | None = None,
                 auto_snapshot: bool = False,
                 stage: Callable[[str], None] | None = None,
                 domain_override: str | None = None) -> RunOutcome:
    """One workflow run. `progress` gets each finished node's name; `should_stop` is checked
    between nodes (a timeout stops at the next node boundary, raising RunStopped).
    `offline` (B5) answers every LLM call from the cache and uses stored pools only."""
    settings = settings or get_settings()
    depth = PROFILES[profile]
    run_id = run_id or new_run_id()
    run_dir = (runs_dir or settings.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(settings.log_level, log_file=run_dir / "run.log.jsonl", console=False,
                      secrets=settings.all_secrets())
    if real_llm and not snapshot_id:
        raise ValueError("--llm real needs --snapshot: the fixture corpus is a mock")
    routing: dict[str, Any] | None = None
    route = None
    if auto_snapshot and real_llm and not offline and idea_id is None:
        from orchestration.routing import route_snapshot
        from orchestration.services import make_embedder, make_llm

        embedders: list[Any] = []

        def embed(texts: Any) -> Any:  # loaded only when the embedding fallback is needed
            if not embedders:
                embedders.append(make_embedder(settings))
            return embedders[0].embed(texts)

        route = route_snapshot(
            settings=settings, idea_text=idea_text, as_of=as_of, profile=profile,
            requested=snapshot_id, run_id=run_id,
            llm=make_llm(settings, max_calls=20, command="route-snapshot"),
            build=lambda plan, when: _build_topic_snapshot(settings, profile, run_id, plan, when,
                                                           echo),
            echo=echo or print, stage=stage, override=domain_override, embed=embed)
        snapshot_id = route.snapshot_id
        routing = route.as_dict()
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"  # local model files only
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    deps = (build_snapshot_deps(settings, depth, snapshot_id, real_llm=real_llm,
                                max_calls=max_calls, pools=real_llm and store_db,
                                echo=echo, offline=offline) if snapshot_id
            else build_mock_deps(settings, depth, mock_corpus_dir or settings.mock_corpus_dir))
    # Idea mode: a typed idea on a real snapshot (dev ideas, replays and mock runs are not), so
    # every measured number (dev ideas, eval commands) keeps its path (IDEA_MODE_GUARDS).
    idea_mode = idea_id is None and snapshot_id is not None
    domain_info = _domain_info(settings, deps.retriever.snapshot_id if snapshot_id else None)
    if idea_mode:
        deps.idea_mode = deps.scope_guards = True
    if domain_info:
        deps.domain_banner = domain_info["banner"]
    if domain_info and not domain_info["measured"]:
        from orchestration.routing import UNMEASURED_BASIS

        deps.evaluation_basis = {"unmeasured": True, "text": UNMEASURED_BASIS
                                 + (f". {domain_info['evidence']}" if domain_info.get("evidence")
                                    else ""),
                                 "domain": domain_info["domain"]}
    else:
        try:
            from eval.gold_loaders import evaluation_basis

            deps.evaluation_basis = evaluation_basis(settings.gold_dev_dir)  # counts only (D1)
        except (OSError, ValueError) as exc:
            deps.evaluation_basis = {"unavailable": str(exc)[:100]}
    started_at = utc_now()

    with run_context(run_id):
        run = RunContext(as_of_date=as_of, corpus_snapshot_id=deps.retriever.snapshot_id,
                         config_hash=config_hash(settings),
                         **stamp(run_id=run_id, is_mock=deps.is_mock,
                                 producer=producer_name(ORCHESTRATOR, ORCHESTRATOR_VERSION)))
        log_event(logger, "run_started", profile=depth.name, as_of=as_of.isoformat(),
                  corpus_snapshot_id=run.corpus_snapshot_id, is_mock=deps.is_mock)
        final = stream_graph(build_graph(deps),
                             {"run": run, "idea_text": idea_text, "records": [run]},
                             progress, should_stop)
        records: list[BaseContract] = final["records"]
        details = [*final.get("e6_details", []), *final.get("e7_details", [])]
        report = final["report"]
        export_paths = e8_report.export(
            e8_report.ReportResult(report, final["export_allowed"], final["export_message"]),
            run_dir) if final["export_allowed"] else []
        if export_paths:
            report = report.model_copy(update={"export_paths": export_paths})
            records = [report if r is final["report"] else r for r in records]
        verdicts = list(latest_verdicts(final["verdicts"]).values())
        counts: dict[str, int] = defaultdict(int)
        for record in records:
            counts[type(record).__name__] += 1
        summary: dict[str, Any] = {
            "run_id": run_id,
            "started_at": started_at.isoformat(),
            "finished_at": utc_now().isoformat(),
            "as_of_date": as_of.isoformat(),
            "profile": depth.model_dump(mode="json"),
            "is_mock": deps.is_mock,
            "corpus_snapshot_id": run.corpus_snapshot_id,
            "config_hash": run.config_hash,
            "model_ids": {
                "llm": llm_model_ids(deps.usage.records),
                "nli": deps.nli.model_id, "embedder": deps.embedder.model_id,
                "reranker": deps.reranker.model_id,
            },
            "idea_id": idea_id,
            "prompt_versions": prompt_versions(deps.usage.records),
            "llm_calls": llm_call_counts(deps.usage.records),
            "e1": {"method": final.get("e1_method"), "llm_failure": final.get("e1_failure"),
                   "queries": final.get("e1_queries", []),
                   "prompt_version": e1_idea.PROMPT_VERSION},
            "e4": final.get("e4_stats", {}),
            "landscape": final.get("landscape", {}),
            "record_counts": dict(sorted(counts.items())),
            "mock_records": sum(r.is_mock for r in records),
            "verdicts": [{"gap_id": v.gap_id, "status": v.status,
                          "search_rounds": v.search_rounds} for v in verdicts],
            "export": {"allowed": final["export_allowed"], "message": final["export_message"],
                       "paths": export_paths},
            "e6": final.get("e6_stats", {}), "e7": final.get("e7_stats", {}),
            "measurements": final.get("measurements", {}),
            "incomplete_gaps": final.get("incomplete_gaps", {}),
            "evaluation_basis": deps.evaluation_basis,
            **({"snapshot_routing": routing} if routing is not None else {}),
            **({"domain": domain_info} if domain_info else {}),
            **({"idea_mode_guards_version": IDEA_MODE_GUARDS,
                "gap_specificity": final.get("gap_specificity", {})} if idea_mode else {}),
            "llm_usage": deps.usage.records,
        }
        write_run_folder(run_dir, records, summary)
        (run_dir / "details.json").write_text(json.dumps(details, indent=2, default=str,
                                                         ensure_ascii=False), encoding="utf-8")
        stored = False
        if store_db:
            inserted = store_run(settings.database_url, records, summary, details)
            stored = True
            log_event(logger, "run_stored", inserted=inserted, total=len(records))
        log_event(logger, "run_finished", export_allowed=final["export_allowed"],
                  export_message=final["export_message"])

    return RunOutcome(run_id=run_id, run_dir=run_dir, records=records, idea=final["idea"],
                      report=report, final_verdicts=verdicts,
                      export_allowed=final["export_allowed"],
                      export_message=final["export_message"], summary=summary,
                      stored_in_db=stored)
