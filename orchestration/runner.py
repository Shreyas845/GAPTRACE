"""Run the workflow once and record it (DECISIONS D-060): run folder, summary, database."""

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from contracts import BaseContract, GapVerdict, IdeaProfile, Report, RunContext
from contracts.ids import run_id as new_run_id
from core.config import PROFILES, Settings, config_hash, get_settings
from core.db import make_engine, repository
from core.logging import configure_logging, get_logger, log_event, run_context
from core.provenance import producer_name, stamp, utc_now
from engines import e1_idea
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


def store_run(database_url: str, records: list[BaseContract], summary: dict[str, Any]) -> int:
    engine = make_engine(database_url)
    try:
        with Session(engine) as session, session.begin():
            inserted = repository.insert_many(session, records)
            repository.save_run_summary(
                session, run_id=summary["run_id"],
                started_at=datetime.fromisoformat(summary["started_at"]),
                finished_at=datetime.fromisoformat(summary["finished_at"]),
                status="finished", summary=summary)
        return inserted
    finally:
        engine.dispose()


def run_pipeline(*, idea_text: str, as_of: date, profile: str, runs_dir: Path | None = None,
                 mock_corpus_dir: Path | None = None, store_db: bool = True,
                 snapshot_id: str | None = None,
                 settings: Settings | None = None) -> RunOutcome:
    settings = settings or get_settings()
    depth = PROFILES[profile]
    run_id = new_run_id()
    run_dir = (runs_dir or settings.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(settings.log_level, log_file=run_dir / "run.log.jsonl", console=False,
                      secrets=settings.all_secrets())
    deps = (build_snapshot_deps(settings, depth, snapshot_id) if snapshot_id
            else build_mock_deps(settings, depth, mock_corpus_dir or settings.mock_corpus_dir))
    started_at = utc_now()

    with run_context(run_id):
        run = RunContext(as_of_date=as_of, corpus_snapshot_id=deps.retriever.snapshot_id,
                         config_hash=config_hash(settings),
                         **stamp(run_id=run_id, is_mock=deps.is_mock,
                                 producer=producer_name(ORCHESTRATOR, ORCHESTRATOR_VERSION)))
        log_event(logger, "run_started", profile=depth.name, as_of=as_of.isoformat(),
                  corpus_snapshot_id=run.corpus_snapshot_id, is_mock=deps.is_mock)
        final = build_graph(deps).invoke(
            {"run": run, "idea_text": idea_text, "records": [run]},
            config={"recursion_limit": RECURSION_LIMIT})
        records: list[BaseContract] = final["records"]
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
                "llm": sorted({f"{u['provider']}/{u['model']}" for u in deps.usage.records}),
                "nli": deps.nli.model_id, "embedder": deps.embedder.model_id,
                "reranker": deps.reranker.model_id,
            },
            "prompt_versions": {"e1_idea": e1_idea.PROMPT_VERSION},
            "record_counts": dict(sorted(counts.items())),
            "mock_records": sum(r.is_mock for r in records),
            "verdicts": [{"gap_id": v.gap_id, "status": v.status,
                          "search_rounds": v.search_rounds} for v in verdicts],
            "export": {"allowed": final["export_allowed"], "message": final["export_message"]},
            "llm_usage": deps.usage.records,
        }
        write_run_folder(run_dir, records, summary)
        stored = False
        if store_db:
            inserted = store_run(settings.database_url, records, summary)
            stored = True
            log_event(logger, "run_stored", inserted=inserted, total=len(records))
        log_event(logger, "run_finished", export_allowed=final["export_allowed"],
                  export_message=final["export_message"])

    return RunOutcome(run_id=run_id, run_dir=run_dir, records=records, idea=final["idea"],
                      report=final["report"], final_verdicts=verdicts,
                      export_allowed=final["export_allowed"],
                      export_message=final["export_message"], summary=summary,
                      stored_in_db=stored)
