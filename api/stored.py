"""Stored-run player (D-187): read a finished run folder, never run an engine.

`runs/<run_id>/` holds `summary.json`, `contracts/Report.json`, `run.log.jsonl` and the
exported files. This module lists those runs, turns the run log into a stage timeline for
the player, and returns the report in the same shape as a job's report. Everything here is a
read of files the run already wrote; nothing is recomputed, and the timeline is display only
(times are when each stage's logged events happened).
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from api.jobs import STEP_LABELS, STEPS

RUN_ID = re.compile(r"^R-[0-9A-Z]{26}$")

# Which stage a logged event belongs to: LLM prompt names and engine events (display only).
PROMPT_STEPS = (("e1_", "e1_idea"), ("e4_gap", "e4_extract"), ("e4_competitor", "e4_extract"),
                ("e5_condition", "e5_form"), ("e4_closure", "e4_closure"),
                ("e5_second_opinion", "e5_verify"), ("e3_", "e3_landscape"),
                ("e6_", "e6_align"), ("e7_", "e7_feasibility"))
EVENT_STEPS = {"pool_ranking": "e2_closure", "run_stored": "e8_report",
               "run_finished": "e8_report"}


class StoredRunMissing(LookupError):
    pass


def run_dir(runs_dir: Path, run_id: str) -> Path:
    """The folder of a finished run; the ID is checked first, so no path can escape."""
    if not RUN_ID.match(run_id):
        raise StoredRunMissing(run_id)
    path = runs_dir / run_id
    if not (path / "summary.json").is_file() or not (path / "contracts" / "Report.json").is_file():
        raise StoredRunMissing(run_id)
    return path


def _summary(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    return data


def _profile(summary: dict[str, Any]) -> str | None:
    p = summary.get("profile")
    return p.get("name") if isinstance(p, dict) else p


def list_runs(runs_dir: Path) -> list[dict[str, Any]]:
    """Finished runs with a stored report, newest first."""
    out = []
    for path in runs_dir.glob("R-*"):
        try:
            run_dir(runs_dir, path.name)
            s = _summary(path)
        except (StoredRunMissing, OSError, ValueError):
            continue
        export = s.get("export") or {}
        out.append({"run_id": s.get("run_id", path.name), "idea_id": s.get("idea_id"),
                    "as_of": s.get("as_of_date"), "snapshot": s.get("corpus_snapshot_id"),
                    "profile": _profile(s), "is_mock": bool(s.get("is_mock")),
                    "started_at": s.get("started_at"), "finished_at": s.get("finished_at"),
                    "export_allowed": bool(export.get("allowed")),
                    "incomplete_gaps": len(s.get("incomplete_gaps") or {})})
    return sorted(out, key=lambda r: r["finished_at"] or "", reverse=True)


def _step_of(record: dict[str, Any]) -> str | None:
    prompt = record.get("prompt") or record.get("prompt_name")
    if prompt:
        return next((step for prefix, step in PROMPT_STEPS if prompt.startswith(prefix)), None)
    return EVENT_STEPS.get(str(record.get("event")))


def timeline(path: Path, started_at: str | None) -> list[dict[str, Any]]:
    """Per stage, in run order: seconds from the start of its first and last logged event,
    and how many events it logged (no prompt text, keys or idea text is in the log)."""
    t0 = datetime.fromisoformat(started_at) if started_at else None
    seen: dict[str, list[float]] = {}
    log = path / "run.log.jsonl"
    lines = log.read_text(encoding="utf-8").splitlines() if log.is_file() else []
    for line in lines:
        try:
            record = json.loads(line)
            ts = datetime.fromisoformat(record["ts"])
        except (ValueError, KeyError):
            continue
        t0 = t0 or ts
        step = _step_of(record)
        if step is not None:
            seen.setdefault(step, []).append((ts - t0).total_seconds())
    out = []
    for step in STEPS:
        times = seen.get(step)
        out.append({"step": step, "label": STEP_LABELS[step],
                    "start_s": round(min(times), 1) if times else None,
                    "end_s": round(max(times), 1) if times else None,
                    "events": len(times or [])})
    return out


def view(runs_dir: Path, run_id: str) -> dict[str, Any]:
    path = run_dir(runs_dir, run_id)
    s = _summary(path)
    export = s.get("export") or {}
    started, finished = s.get("started_at"), s.get("finished_at")
    duration = None
    if started and finished:
        duration = round((datetime.fromisoformat(finished)
                          - datetime.fromisoformat(started)).total_seconds(), 1)
    return {"run_id": run_id, "idea_id": s.get("idea_id"), "as_of": s.get("as_of_date"),
            "snapshot": s.get("corpus_snapshot_id"), "profile": _profile(s),
            "is_mock": bool(s.get("is_mock")), "started_at": started, "finished_at": finished,
            "duration_s": duration, "export_allowed": bool(export.get("allowed")),
            "export_message": export.get("message"), "llm_calls": s.get("llm_calls"),
            "incomplete_gaps": s.get("incomplete_gaps") or {},
            "steps": list(STEPS), "timeline": timeline(path, started)}


def report(runs_dir: Path, run_id: str) -> tuple[Any, dict[str, Any]]:
    """The stored Report contract and the run's export decision."""
    from contracts import Report

    path = run_dir(runs_dir, run_id)
    records = json.loads((path / "contracts" / "Report.json").read_text(encoding="utf-8"))
    record = records[-1] if isinstance(records, list) else records
    return Report.model_validate(record), _summary(path).get("export") or {}
