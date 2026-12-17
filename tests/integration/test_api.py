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


def client(tmp_path: Path, runner: Any = mock_runner, store: Any = None,
           **kw: Any) -> tuple[TestClient, JobManager]:
    manager = JobManager(runner, tmp_path, heartbeat_s=0.05, secrets=[SECRET], **kw)
    app = create_app(manager, defaults={"snapshot": "S-1", "as_of": "2026-12-01",
                                        "idea_ids": ["TH-I06"]}, store=store)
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
    assert c.get("/basic").status_code == 200  # the Phase 5 form stays reachable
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


REPORT_KEYS = {"report_id", "run_id", "sections", "citation_checks", "wording_violations",
               "export_allowed", "export_message", "markdown"}
ADDED_KEYS = {"gap_timeline", "passages", "enrichment"}  # D-185, additive and read-only


def done_runner(tmp_path: Path) -> Any:
    def done(**kw: Any) -> Any:
        report = make_report().model_copy(update={"sections": [{"title": "Gap verdicts",
            "items": [{"gap_id": "G-1", "status": "OPEN", "rule_version": "e5-rules-3",
                       "summary": "G-1 is OPEN.", "statement": "s", "source_quotes": [],
                       "conditions": []}]}]})
        return SimpleNamespace(run_id="R-x", run_dir=tmp_path, report=report,
                               export_allowed=False, export_message="Export refused: x",
                               summary={"llm_calls": {}})
    return done


def test_the_report_only_gains_the_additive_fields(tmp_path: Path) -> None:
    c, _ = client(tmp_path, runner=done_runner(tmp_path))
    job = wait(c, c.post("/api/runs", json={"as_of": "2026-12-01", "idea_text": "x",
                                            "mode": "mock"}).json()["job_id"])
    report = c.get(f"/api/runs/{job['job_id']}/report").json()
    assert set(report) == REPORT_KEYS | ADDED_KEYS
    assert report["gap_timeline"] == {} and report["passages"] == {}
    assert report["enrichment"]["note"] == "No record store is connected."
    assert report["export_allowed"] is False and report["export_message"] == "Export refused: x"


def test_a_connected_store_fills_the_timeline_once_per_job(tmp_path: Path) -> None:
    class Store:
        calls = 0

        def chunks(self, ids: list[str]) -> dict[str, Any]:
            Store.calls += 1
            return {}

        def available_dates(self, ids: list[str]) -> dict[str, Any]:
            return {}

        def verdicts(self, ids: list[str]) -> list[Any]:
            return []

    c, _ = client(tmp_path, runner=done_runner(tmp_path), store=Store())
    job = wait(c, c.post("/api/runs", json={"as_of": "2026-12-01", "idea_text": "x",
                                            "mode": "mock"}).json()["job_id"])
    for _ in range(2):
        report = c.get(f"/api/runs/{job['job_id']}/report").json()
    assert report["gap_timeline"]["G-1"]["closing_paper"] is None
    assert report["enrichment"]["note"] is None and Store.calls == 1


def test_the_ui_files_are_served_locally_and_name_no_external_host(tmp_path: Path) -> None:
    c, _ = client(tmp_path)
    page = c.get("/").text
    assert "/ui/app.js" in page
    ui = Path(__file__).resolve().parents[2] / "api" / "static" / "ui"
    files = [f for f in ui.rglob("*") if f.suffix in {".html", ".js", ".css"}]
    assert files
    for f in files:
        served = c.get("/ui/" + f.relative_to(ui).as_posix())
        assert served.status_code == 200, f
        text = served.text.replace("http://www.w3.org/2000/svg", "")  # a namespace, not a URL
        assert "http://" not in text and "https://" not in text and "//cdn" not in text, f


# -- stored-run player (D-187): read-only views of finished run folders ---------------------

STORED_ID = "R-01TESTSTORED0000000000000A"


def write_stored_run(root: Path, run_id: str, *, allowed: bool) -> None:
    """A finished run folder as the runner writes it (summary, Report contract, run log)."""
    folder = root / run_id
    (folder / "contracts").mkdir(parents=True)
    message = "Export allowed." if allowed else "Export refused: 1 unverified quote(s)."
    (folder / "summary.json").write_text(json.dumps({
        "run_id": run_id, "idea_id": "TH-I06", "as_of_date": "2026-12-01",
        "corpus_snapshot_id": "S-1", "profile": {"name": "fast"}, "is_mock": False,
        "started_at": "2026-12-07T10:00:00+00:00", "finished_at": "2026-12-07T10:02:00+00:00",
        "export": {"allowed": allowed, "message": message}, "llm_calls": {},
        "incomplete_gaps": {}}), encoding="utf-8")
    report = make_report().model_dump(mode="json")
    (folder / "contracts" / "Report.json").write_text(json.dumps([report]), encoding="utf-8")
    events = [("2026-12-07T10:00:00+00:00", {"event": "run_started"}),
              ("2026-12-07T10:00:05+00:00", {"event": "llm_call", "prompt": "e1_formalize"}),
              ("2026-12-07T10:00:40+00:00", {"event": "llm_call", "prompt": "e4_gap_source"}),
              ("2026-12-07T10:01:00+00:00", {"event": "pool_ranking"}),
              ("2026-12-07T10:01:10+00:00", {"event": "llm_call", "prompt": "e4_closure_batch"}),
              ("2026-12-07T10:01:50+00:00", {"event": "llm_call", "prompt": "e6_anticipation"}),
              ("2026-12-07T10:02:00+00:00", {"event": "run_finished"})]
    (folder / "run.log.jsonl").write_text("".join(
        json.dumps({"ts": ts, "run_id": run_id, **e}) + "\n" for ts, e in events),
        encoding="utf-8")
    (folder / "report.md").write_text("# stored report", encoding="utf-8")
    write_pdf("<p>stored report</p>", folder / "report.pdf")


def refuses(**kw: Any) -> Any:
    raise AssertionError("the stored-run player must not start an engine run")


def test_a_stored_run_is_listed_played_and_shown_without_running_an_engine(
        tmp_path: Path) -> None:
    write_stored_run(tmp_path, STORED_ID, allowed=True)
    c, _ = client(tmp_path, runner=refuses)
    listed = c.get("/api/stored-runs").json()
    assert [r["run_id"] for r in listed] == [STORED_ID]
    assert listed[0]["idea_id"] == "TH-I06" and listed[0]["export_allowed"] is True
    view = c.get(f"/api/stored-runs/{STORED_ID}").json()
    assert view["duration_s"] == 120.0 and view["steps"][0] == "e1_idea"
    stages = {s["step"]: s for s in view["timeline"]}
    assert list(stages) == view["steps"]
    assert stages["e1_idea"]["start_s"] == 5.0 and stages["e4_extract"]["start_s"] == 40.0
    assert stages["e2_closure"]["events"] == 1 and stages["e4_closure"]["start_s"] == 70.0
    assert stages["e6_align"]["end_s"] == 110.0 and stages["e8_report"]["end_s"] == 120.0
    assert stages["e3_landscape"]["start_s"] is None  # nothing logged: shown as such
    report = c.get(f"/api/stored-runs/{STORED_ID}/report").json()
    assert set(REPORT_KEYS) <= set(report) and set(ADDED_KEYS) <= set(report)
    assert report["export_allowed"] is True and report["export_message"] == "Export allowed."
    assert c.get(f"/api/stored-runs/{STORED_ID}/export/md").text == "# stored report"
    assert c.get(f"/api/stored-runs/{STORED_ID}/export/pdf").status_code == 200
    assert c.get("/api/runs").json() == []  # no job was created


def test_a_stored_run_keeps_its_export_refusal_and_bad_ids_are_404(tmp_path: Path) -> None:
    write_stored_run(tmp_path, STORED_ID, allowed=False)
    c, _ = client(tmp_path, runner=refuses)
    report = c.get(f"/api/stored-runs/{STORED_ID}/report").json()
    assert report["export_allowed"] is False
    assert report["export_message"] == "Export refused: 1 unverified quote(s)."
    for fmt in ("md", "pdf"):
        refused = c.get(f"/api/stored-runs/{STORED_ID}/export/{fmt}")
        assert refused.status_code == 409
        assert refused.json()["detail"] == "Export refused: 1 unverified quote(s)."
    for bad in ("R-unknown", "..", "R-01TESTSTORED0000000000000B", "jobs"):
        assert c.get(f"/api/stored-runs/{bad}").status_code == 404
        assert c.get(f"/api/stored-runs/{bad}/report").status_code == 404


def test_exports_still_download_after_a_server_restart(tmp_path: Path) -> None:
    """Jobs live in memory. A finished job writes runs/jobs/<job_id>.run, so after a restart
    the job ID still downloads both files (the page used to save a 404 JSON body)."""
    write_stored_run(tmp_path, STORED_ID, allowed=True)

    def done(**kw: Any) -> Any:
        return SimpleNamespace(run_id=STORED_ID, run_dir=tmp_path / STORED_ID,
                               report=make_report(), export_allowed=True,
                               export_message="Export allowed.", summary={"llm_calls": {}})

    c, _ = client(tmp_path, runner=done)
    job_id = wait(c, c.post("/api/runs", json={"as_of": "2026-12-01", "idea_text": "x",
                                               "mode": "mock"}).json()["job_id"])["job_id"]
    assert (tmp_path / "jobs" / f"{job_id}.run").read_text(encoding="utf-8") == STORED_ID
    restarted, _ = client(tmp_path)          # a new server: no jobs in memory
    md = restarted.get(f"/api/runs/{job_id}/export/md")
    pdf = restarted.get(f"/api/runs/{job_id}/export/pdf")
    assert md.status_code == 200 and md.text == "# stored report"
    assert md.headers["content-type"].startswith("text/markdown")
    assert md.headers["content-disposition"].startswith("attachment")
    assert pdf.status_code == 200 and pdf.headers["content-type"] == "application/pdf"
    assert pdf.headers["content-disposition"].startswith("attachment")
    assert restarted.get("/api/runs/R-unknown/export/pdf").status_code == 404
