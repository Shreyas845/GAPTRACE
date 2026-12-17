"""Local FastAPI app (Addendum 6 B4, D-161, D-162): submit an idea, poll the job, fetch the
report, export it. Laptop only: `gaptrace serve` binds 127.0.0.1. The idea text goes only to
the workflow (whose private LLM calls reach Groq or a local model, B6); it is never logged
or echoed by these routes, and no route returns a key.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from api import stored
from api.enrich import RecordStore, empty, enrich
from api.jobs import JobManager, RunRequest
from engines.e8_report import render_markdown

STATIC = Path(__file__).resolve().parent / "static"


class SubmitBody(BaseModel):
    as_of: date
    idea_text: str | None = Field(default=None, max_length=5000)
    idea_id: str | None = Field(default=None, max_length=32)
    snapshot: str | None = Field(default=None, max_length=64)
    profile: Literal["fast", "full"] = "fast"
    mode: Literal["real", "offline", "mock"] = "offline"
    max_calls: int | None = Field(default=None, ge=1, le=2000)
    # Typed live ideas: "auto" routes by E1's domain label; a registry domain name or "topic"
    # overrides it (orchestration/routing.py).
    domain: str = Field(default="auto", max_length=40, pattern=r"^[a-z_]+$")

    @model_validator(mode="after")
    def one_idea(self) -> SubmitBody:
        if (self.idea_text is None) == (self.idea_id is None):
            raise ValueError("give exactly one of idea_text or idea_id")
        return self


def create_app(manager: JobManager, *, defaults: dict[str, Any] | None = None,
               store: RecordStore | None = None) -> FastAPI:
    """`store` (read-only) fills the additive report fields of D-185; without it they are
    empty with a note."""
    app = FastAPI(title="GapTrace (local)", docs_url=None, redoc_url=None)
    app.mount("/ui", StaticFiles(directory=STATIC / "ui"), name="ui")

    @app.middleware("http")
    async def revalidate_ui(request: Any, call_next: Any) -> Any:
        # The UI's ES modules are otherwise cached heuristically, so a browser kept serving
        # old scripts after a UI change. no-cache still uses the ETag (a 304 when unchanged).
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/ui/"):
            response.headers["Cache-Control"] = "no-cache"
        return response
    extras: dict[str, dict[str, Any]] = {}  # job_id -> additive fields, computed once

    def job_or_404(job_id: str) -> Any:
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "ui" / "index.html").read_text(encoding="utf-8")

    @app.get("/basic", response_class=HTMLResponse)
    def basic() -> str:
        """The Phase 5 single-page form, kept as a fallback."""
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/api/config")
    def config() -> dict[str, Any]:
        """Defaults for the form (snapshot, as-of, dev idea IDs); never keys."""
        return dict(defaults or {})

    @app.post("/api/runs", status_code=202)
    def submit(body: SubmitBody) -> dict[str, Any]:
        try:
            job = manager.submit(RunRequest(**body.model_dump()))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        return job.view()

    @app.get("/api/runs")
    def list_runs() -> list[dict[str, Any]]:
        return [j.view() for j in sorted(manager.jobs.values(), key=lambda j: j.created_at,
                                         reverse=True)]

    @app.get("/api/runs/{job_id}")
    def status(job_id: str) -> dict[str, Any]:
        view: dict[str, Any] = job_or_404(job_id).view()
        return view

    @app.get("/api/runs/{job_id}/report")
    def report(job_id: str) -> dict[str, Any]:
        job = job_or_404(job_id)
        if job.outcome is None:
            raise HTTPException(409, f"job is {job.status}; no report yet")
        r = job.outcome.report
        if job_id not in extras:
            extras[job_id] = (enrich(r.sections, store) if store is not None
                              else empty("No record store is connected."))
        return {"report_id": r.report_id, "run_id": r.run_id, "sections": r.sections,
                "citation_checks": r.citation_checks,
                "wording_violations": r.wording_violations,
                "export_allowed": job.outcome.export_allowed,
                "export_message": job.outcome.export_message,
                "markdown": render_markdown(r),
                **extras[job_id]}  # D-185: additive, read-only

    @app.get("/api/runs/{job_id}/export/{fmt}")
    def export(job_id: str, fmt: Literal["md", "pdf"]) -> FileResponse:
        if manager.get(job_id) is None:
            # Jobs live in memory: after a restart, serve the finished run's folder (the same
            # export gate as the stored-run player). Unknown IDs still get 404.
            run_id = manager.run_for_job(job_id)
            if run_id is not None:
                return stored_export(run_id, fmt)
        job = job_or_404(job_id)
        if job.outcome is None:
            raise HTTPException(409, f"job is {job.status}; no report yet")
        if not job.outcome.export_allowed:
            raise HTTPException(409, job.outcome.export_message)
        path = job.outcome.run_dir / f"report.{fmt}"
        if not path.exists():
            raise HTTPException(404, "export file missing")
        media = "text/markdown" if fmt == "md" else "application/pdf"
        return FileResponse(path, media_type=media, filename=f"gaptrace-{job_id}.{fmt}")

    # -- stored-run player (D-187): read-only views of finished run folders; no engine runs --
    stored_extras: dict[str, dict[str, Any]] = {}

    def stored_or_404(read: Any, run_id: str) -> Any:
        try:
            return read(manager.runs_dir, run_id)
        except stored.StoredRunMissing:
            raise HTTPException(404, "no stored run with this ID") from None

    @app.get("/api/stored-runs")
    def stored_runs() -> list[dict[str, Any]]:
        return stored.list_runs(manager.runs_dir)

    @app.get("/api/stored-runs/{run_id}")
    def stored_run(run_id: str) -> dict[str, Any]:
        view: dict[str, Any] = stored_or_404(stored.view, run_id)
        return view

    @app.get("/api/stored-runs/{run_id}/report")
    def stored_report(run_id: str) -> dict[str, Any]:
        r, decision = stored_or_404(stored.report, run_id)
        if run_id not in stored_extras:
            stored_extras[run_id] = (enrich(r.sections, store) if store is not None
                                     else empty("No record store is connected."))
        return {"report_id": r.report_id, "run_id": r.run_id, "sections": r.sections,
                "citation_checks": r.citation_checks,
                "wording_violations": r.wording_violations,
                "export_allowed": bool(decision.get("allowed")),
                "export_message": decision.get("message"),
                "markdown": render_markdown(r),
                **stored_extras[run_id]}

    @app.get("/api/stored-runs/{run_id}/export/{fmt}")
    def stored_export(run_id: str, fmt: Literal["md", "pdf"]) -> FileResponse:
        path = stored_or_404(stored.run_dir, run_id)
        _, decision = stored_or_404(stored.report, run_id)
        if not decision.get("allowed"):
            raise HTTPException(409, decision.get("message") or "Export refused.")
        file = path / f"report.{fmt}"
        if not file.exists():
            raise HTTPException(404, "export file missing")
        media = "text/markdown" if fmt == "md" else "application/pdf"
        return FileResponse(file, media_type=media, filename=f"gaptrace-{run_id}.{fmt}")

    return app
