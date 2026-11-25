import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from orchestration.cli import app
from tests.factories import ALL_FACTORIES

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
ALL_TYPES = {type(f()).__name__ for f in ALL_FACTORIES}


def invoke(tmp_path: Path, *extra: str) -> tuple[int, str]:
    result = CliRunner().invoke(app, [
        "run", "--idea-file", str(FIXTURES / "idea_rag.txt"), "--as-of", "2026-12-01",
        "--profile", "fast", "--runs-dir", str(tmp_path), *extra])
    return result.exit_code, result.output


def test_cli_writes_a_run_folder_with_every_contract_type(tmp_path: Path) -> None:
    code, output = invoke(tmp_path, "--no-db")
    assert code == 0, output
    (run_dir,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert run_dir.name.startswith("R-")
    contract_files = {p.stem for p in (run_dir / "contracts").glob("*.json")}
    assert contract_files == ALL_TYPES
    for path in (run_dir / "contracts").glob("*.json"):
        objects = json.loads(path.read_text(encoding="utf-8"))
        assert objects and all(o["is_mock"] is True for o in objects)
        assert all(o["run_id"] == run_dir.name for o in objects)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["run_id"] == run_dir.name
    assert summary["profile"]["name"] == "fast"
    assert summary["export"]["allowed"] is False
    assert summary["model_ids"]["nli"] and summary["prompt_versions"]
    assert summary["corpus_snapshot_id"]
    assert (run_dir / "run.log.jsonl").stat().st_size > 0
    assert "Export refused" in output


def test_cli_rejects_unknown_profile(tmp_path: Path) -> None:
    code, _ = invoke(tmp_path, "--no-db", "--profile", "turbo")
    assert code != 0


@pytest.mark.db
def test_cli_stores_every_contract_in_the_database(
        tmp_path: Path, pg_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from sqlalchemy import create_engine, func, select

    from core.config import get_settings
    from core.db.models import CONTRACT_MODELS

    monkeypatch.setenv("GAPTRACE_DATABASE_URL", pg_url)
    get_settings.cache_clear()
    try:
        code, output = invoke(tmp_path)
    finally:
        get_settings.cache_clear()
    assert code == 0, output
    run_id = next(p for p in tmp_path.iterdir() if p.is_dir()).name
    engine = create_engine(pg_url)
    with engine.connect() as conn:
        for row_type in CONTRACT_MODELS.values():
            table = row_type.__table__
            n = conn.scalar(select(func.count()).select_from(table)
                            .where(table.c.run_id == run_id))
            assert n, f"no {table} rows for {run_id}"
    engine.dispose()


def test_idea_id_reads_the_idea_text_from_a_dev_ideas_file(tmp_path: Path) -> None:
    """Synthetic dev file (never the real gold set); --idea-id reads it without writing."""
    import csv

    import typer

    from orchestration.cli import _idea_text

    text = "A synthetic idea. It has a method. It is tested on a benchmark."
    path = tmp_path / "ideas_synthetic.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["idea_id", "labeler", "domain", "idea_text", "idea_type",
                         "anticipating_paper_id", "target_row_id", "notes"])
        writer.writerow(["SY-I01", "synthetic", "nlp", text,
                         "ANTICIPATED", "arXiv:2005.11401", "", "synthetic fixture"])
    before = path.read_bytes()
    assert _idea_text(None, "SY-I01", tmp_path) == text
    assert path.read_bytes() == before
    with pytest.raises(typer.BadParameter):
        _idea_text(None, "SY-I99", tmp_path)
    with pytest.raises(typer.BadParameter):
        _idea_text(None, None, tmp_path)
