"""Background jobs for the local API (Addendum 6 B4, D-173).

One worker thread runs one workflow at a time. Each job has a status, the current step,
a heartbeat (refreshed every few seconds and appended to runs/jobs/<job_id>.heartbeat.log),
and a timeout checked between workflow steps. The job log holds step names and pool
progress only: never the idea text and never a key (B6).
"""

from __future__ import annotations

import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from contracts.ids import run_id as new_run_id
from orchestration.runner import RunOutcome, RunStopped

STEPS = ("e1_idea", "e2_discover", "e4_extract", "e5_form", "e2_closure", "e4_closure",
         "e5_verify", "e3_landscape", "e6_align", "e7_feasibility", "e8_report")
STEP_LABELS = {"e1_idea": "E1 idea formalization", "e2_discover": "E2 discovery",
               "e4_extract": "E4 evidence extraction", "e5_form": "E5 gaps and conditions",
               "e2_closure": "E2 closure retrieval", "e4_closure": "E4 closure step",
               "e5_verify": "E5 verification on gap pools", "e3_landscape": "E3 landscape",
               "e6_align": "E6 idea alignment", "e7_feasibility": "E7 feasibility",
               "e8_report": "E8 report",
               # not a workflow node: routing builds a topic snapshot before E2 (routing.py)
               "e2_corpus": "E2 topic corpus build"}


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass
class RunRequest:
    as_of: date
    idea_text: str | None = None
    idea_id: str | None = None
    snapshot: str | None = None
    profile: str = "fast"
    mode: str = "offline"            # real, offline or mock
    max_calls: int | None = None
    domain: str = "auto"             # routing override for typed live ideas (routing.py)


@dataclass
class Job:
    job_id: str
    request: RunRequest
    status: str = "queued"           # queued, running, finished, failed, timed_out
    step: str | None = None
    steps_done: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=_now)
    started_at: datetime | None = None
    heartbeat_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None
    snapshot_used: str | None = None   # set when routing chose another snapshot
    domain: dict[str, Any] | None = None  # the run's domain and banner (summary["domain"])
    log: deque[str] = field(default_factory=lambda: deque(maxlen=200))
    outcome: RunOutcome | None = None

    def view(self) -> dict[str, Any]:
        o = self.outcome
        elapsed = ((self.finished_at or _now()) - self.started_at).total_seconds() \
            if self.started_at else 0.0
        return {
            "job_id": self.job_id, "status": self.status, "step": self.step,
            "step_label": STEP_LABELS.get(self.step or "", self.step),
            "steps_done": self.steps_done, "steps": list(STEPS),
            "mode": self.request.mode, "idea_id": self.request.idea_id,
            "as_of": self.request.as_of.isoformat(),
            "snapshot": self.snapshot_used or self.request.snapshot,
            "snapshot_requested": self.request.snapshot,
            "domain_override": self.request.domain, "domain": self.domain,
            "profile": self.request.profile,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "heartbeat_at": self.heartbeat_at.isoformat() if self.heartbeat_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "elapsed_s": round(elapsed, 1), "error": self.error, "log": list(self.log)[-40:],
            "run_id": o.run_id if o else None,
            "export_allowed": o.export_allowed if o else None,
            "export_message": o.export_message if o else None,
            "llm_calls": o.summary.get("llm_calls") if o else None,
        }


Runner = Callable[..., RunOutcome]


class JobManager:
    def __init__(self, runner: Runner, runs_dir: Path, *, timeout_s: float = 3600.0,
                 heartbeat_s: float = 5.0, idea_lookup: Callable[[str], str] | None = None,
                 secrets: list[str] | None = None) -> None:
        self.runner = runner
        self.runs_dir = runs_dir
        self.timeout_s = timeout_s
        self.heartbeat_s = heartbeat_s
        self.idea_lookup = idea_lookup
        self.secrets = [s for s in (secrets or []) if s]
        self.jobs: dict[str, Job] = {}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gaptrace-job")
        self._lock = threading.Lock()

    def submit(self, request: RunRequest) -> Job:
        if (request.idea_text is None) == (request.idea_id is None):
            raise ValueError("give exactly one of idea_text or idea_id")
        if request.mode not in ("real", "offline", "mock"):
            raise ValueError("mode must be real, offline or mock")
        if request.mode != "mock" and not request.snapshot:
            raise ValueError("real and offline runs need a snapshot")
        job = Job(job_id=new_run_id(), request=request)
        with self._lock:
            self.jobs[job.job_id] = job
        self._pool.submit(self._run, job)
        return job

    def redact(self, text: str) -> str:
        for secret in self.secrets:
            text = text.replace(secret, "[REDACTED]")
        return text

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def run_for_job(self, job_id: str) -> str | None:
        """The run ID a finished job wrote (runs/jobs/<job_id>.run). Jobs live in memory, so
        after a server restart this is how a page that still holds a job ID finds its run."""
        if not job_id.replace("-", "").isalnum():
            return None
        path = self.runs_dir / "jobs" / f"{job_id}.run"
        try:
            run_id = path.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        return run_id if run_id.replace("-", "").isalnum() else None

    def _heartbeat(self, job: Job, stop: threading.Event) -> None:
        path = self.runs_dir / "jobs" / f"{job.job_id}.heartbeat.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        while not stop.is_set():
            job.heartbeat_at = _now()
            with path.open("a", encoding="utf-8") as fh:
                fh.write(f"{job.heartbeat_at.isoformat()} {job.status} step={job.step}\n")
            stop.wait(self.heartbeat_s)
        with path.open("a", encoding="utf-8") as fh:  # the final status ends the log
            fh.write(f"{_now().isoformat()} {job.status} step={job.step}\n")

    def _run(self, job: Job) -> None:
        req = job.request
        job.status, job.started_at = "running", _now()
        stop = threading.Event()
        beat = threading.Thread(target=self._heartbeat, args=(job, stop), daemon=True)
        beat.start()
        deadline = time.monotonic() + self.timeout_s

        def progress(node: str) -> None:
            job.steps_done.append(node)
            # The step shown is the first one not finished yet (the one running now).
            job.step = next((s for s in STEPS if s not in job.steps_done), node)
            job.log.append(f"{_now().isoformat(timespec='seconds')} finished "
                           f"{STEP_LABELS.get(node, node)}")

        def echo(message: str) -> None:
            job.log.append(self.redact(f"{_now().isoformat(timespec='seconds')} "
                                       f"{message[:200]}"))

        try:
            text = req.idea_text if req.idea_text is not None else (
                self.idea_lookup(req.idea_id) if self.idea_lookup and req.idea_id else "")
            job.step = "e1_idea"
            # Typed ideas in live mode are routed to the corpus they belong to (routing.py);
            # dev ideas, offline replays and mock runs keep the requested snapshot.
            routed = req.mode == "real" and req.idea_id is None
            extra: dict[str, Any] = ({"auto_snapshot": True,
                                      "stage": lambda s: setattr(job, "step", s),
                                      "domain_override": req.domain}
                                     if routed else {})
            job.outcome = self.runner(
                idea_text=text, as_of=req.as_of, profile=req.profile, runs_dir=self.runs_dir,
                snapshot_id=req.snapshot if req.mode != "mock" else None,
                real_llm=req.mode in ("real", "offline"), offline=req.mode == "offline",
                max_calls=req.max_calls, idea_id=req.idea_id, echo=echo, progress=progress,
                store_db=req.mode != "mock",
                should_stop=lambda: time.monotonic() > deadline, **extra)
            summary = (job.outcome.summary or {}) if job.outcome else {}
            routing = summary.get("snapshot_routing")
            if routing:
                job.snapshot_used = routing.get("snapshot_id")
            job.domain = summary.get("domain")
            if job.outcome is not None and job.outcome.run_id:
                index = self.runs_dir / "jobs" / f"{job.job_id}.run"
                index.parent.mkdir(parents=True, exist_ok=True)
                index.write_text(job.outcome.run_id, encoding="utf-8")
            job.status = "finished"
        except RunStopped as exc:
            job.status, job.error = "timed_out", str(exc)
        except Exception as exc:  # noqa: BLE001 - reported on the job, never raised
            job.status = "failed"
            job.error = self.redact(f"{type(exc).__name__}: {str(exc)[:300]}")
            job.log.append(self.redact(traceback.format_exc(limit=3)[-600:]))
        finally:
            job.finished_at = _now()
            stop.set()
