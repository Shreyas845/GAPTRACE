import json
from pathlib import Path

from core.logging import configure_logging, get_logger, log_event, run_context


def read_lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_logs_are_structured_json_with_run_id(tmp_path: Path) -> None:
    log_file = tmp_path / "run.log.jsonl"
    configure_logging(log_file=log_file, console=False)
    logger = get_logger("test")
    with run_context("R-TEST"):
        log_event(logger, "hello", count=3)
    line = read_lines(log_file)[-1]
    assert line["event"] == "hello"
    assert line["run_id"] == "R-TEST"
    assert line["count"] == 3
    assert line["level"] == "INFO"
    assert "ts" in line


def test_registered_secrets_are_redacted(tmp_path: Path) -> None:
    log_file = tmp_path / "run.log.jsonl"
    configure_logging(log_file=log_file, console=False, secrets=["sk-very-secret"])
    log_event(get_logger("test"), "oops", note="leaked sk-very-secret here")
    text = log_file.read_text(encoding="utf-8")
    assert "sk-very-secret" not in text
    assert "***" in text
