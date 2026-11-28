"""Local API and UI (Addendum 6 B4, B6): every route, background jobs with steps, heartbeat
and timeout, refused exports, and no key or idea text in any job view. Mock runs only (the
fixture corpus, no database, no network)."""

import json
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.jobs import JobManager
from engines.e8_report import write_pdf
from orchestration.runner import RunStopped, run_pipeline
from tests.factories import make_report

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SECRET = "gsk_test_secret_value_123"
MARKER = "zebra-marker-idea-text"


def mock_runner(**kw: Any) -> Any:
    return run_pipeline(mock_corpus_dir=FIXTURES / "papers", **kw)


def client(tmp_path: Path, runner: Any = mock_runner, **kw: Any) -> tuple[TestClient, JobManager]:
    manager = JobManager(runner, tmp_path, heartbeat_s=0.05, secrets=[SECRET], **kw)
    app = create_app(manager, defaults={"snapshot": "S-1", "as_of": "2026-12-01",
                                        "idea_ids": ["TH-I06"]})
    return TestClient(app), manager


def wait(c: TestClient, job_id: str, timeout: float = 60.0) -> dict[str, Any]:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        view: dict[str, Any] = c.get(f"/api/runs/{job_id}").json()
        if view["status"] not in ("queued", "running"):
            return view
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_index_and_config_routes(tmp_path: Path) -> None:
    c, _ = client(tmp_path)
    page = c.get("/")
    assert page.status_code == 200 and "<title>GapTrace</title>" in page.text
    cfg = c.get("/api/config").json()
    assert cfg["idea_ids"] == ["TH-I06"] and SECRET not in json.dumps(cfg)


def test_a_mock_job_runs_every_step_and_its_export_is_refused(tmp_path: Path) -> None:
    c, _ = client(tmp_path)
    idea = (FIXTURES / "idea_rag.txt").read_text(encoding="utf-8") + " " + MARKER
    res = c.post("/api/runs", json={"as_of": "2026-12-01", "idea_text": idea, "mode": "mock"})
    assert res.status_code == 202
    job = wait(c, res.json()["job_id"])
    assert job["status"] == "finished", job["error"]
    assert job["steps_done"][0] == "e1_idea" and job["steps_done"][-1] == "e8_report"
    assert job["heartbeat_at"] is not None
    beats = (tmp_path / "jobs" / f"{job['job_id']}.heartbeat.log").read_text(encoding="utf-8")
    assert " finished " in beats.splitlines()[-1]
    assert MARKER not in json.dumps(job)  # B6: the idea text is not echoed by the job view
    listed = c.get("/api/runs").json()
    assert MARKER not in json.dumps(listed) and listed[0]["job_id"] == job["job_id"]
    report = c.get(f"/api/runs/{job['job_id']}/report").json()
    titles = [s["title"] for s in report["sections"]]
    assert titles[:6] == ["Idea", "Landscape", "Gap verdicts", "Alignment", "Feasibility",
                          "Limits and unverified items"]
    assert report["export_allowed"] is False and "mock outputs" in report["export_message"]
    for fmt in ("md", "pdf"):
        refused = c.get(f"/api/runs/{job['job_id']}/export/{fmt}")
        assert refused.status_code == 409 and "mock outputs" in refused.json()["detail"]


def test_bad_requests_and_unknown_jobs(tmp_path: Path) -> None:
    c, _ = client(tmp_path)
    assert c.post("/api/runs", json={"as_of": "2026-12-01", "idea_text": "x",
                                     "idea_id": "TH-I06"}).status_code == 422
    assert c.post("/api/runs", json={"as_of": "2026-12-01", "idea_id": "TH-I06",
                                     "mode": "real"}).status_code == 422  # needs a snapshot
    assert c.get("/api/runs/R-missing").status_code == 404
    assert c.get("/api/runs/R-missing/report").status_code == 404
    assert c.get("/api/runs/R-missing/export/md").status_code == 404


def test_a_timeout_stops_the_job_between_steps(tmp_path: Path) -> None:
    c, _ = client(tmp_path, timeout_s=0.0)
    res = c.post("/api/runs", json={"as_of": "2026-12-01", "idea_text": "An idea.",
                                    "mode": "mock"})
    job = wait(c, res.json()["job_id"])
    assert job["status"] == "timed_out" and job["steps_done"] == ["e1_idea"]
    assert job["step"] == "e2_discover"  # the step that would run next, not the finished one
    assert c.get(f"/api/runs/{job['job_id']}/report").status_code == 409


def test_errors_and_logs_never_show_a_key(tmp_path: Path) -> None:
    def leaky(**kw: Any) -> Any:
        kw["echo"](f"pool progress with {SECRET}")
        raise RuntimeError(f"provider said Authorization: Bearer {SECRET}")

    c, _ = client(tmp_path, runner=leaky)
    job = wait(c, c.post("/api/runs", json={"as_of": "2026-12-01", "idea_text": "x",
                                            "mode": "mock"}).json()["job_id"])
    assert job["status"] == "failed" and SECRET not in json.dumps(job)
    assert "[REDACTED]" in job["error"]


def test_an_allowed_export_serves_markdown_and_pdf(tmp_path: Path) -> None:
    run_dir = tmp_path / "R-x"
    run_dir.mkdir()
    (run_dir / "report.md").write_text("# report", encoding="utf-8")
    write_pdf("<p>report</p>", run_dir / "report.pdf")

    def done(**kw: Any) -> Any:
        return SimpleNamespace(run_id="R-x", run_dir=run_dir, report=make_report(),
                               export_allowed=True, export_message="Export allowed.",
                               summary={"llm_calls": {}})

    c, _ = client(tmp_path, runner=done)
    job = wait(c, c.post("/api/runs", json={"as_of": "2026-12-01", "idea_text": "x",
                                            "mode": "mock"}).json()["job_id"])
    md = c.get(f"/api/runs/{job['job_id']}/export/md")
    pdf = c.get(f"/api/runs/{job['job_id']}/export/pdf")
    assert md.status_code == 200 and md.text == "# report"
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")


@pytest.mark.parametrize("stop_after", [1])
def test_stream_graph_raises_run_stopped(tmp_path: Path, stop_after: int) -> None:
    seen: list[str] = []
    with pytest.raises(RunStopped):
        mock_runner(idea_text="An idea.", as_of=date(2026, 12, 1), profile="fast",
                    runs_dir=tmp_path, store_db=False, progress=seen.append,
                    should_stop=lambda: len(seen) >= stop_after)
    assert seen == ["e1_idea"]
