"""Addendum 4 D1: gold answer fields are read only by eval code.

1. A static scan of every non-eval source file fails on any attribute access or string
   naming a gold answer field.
2. `gold_trap` makes GapRow raise when a gold answer field is read from outside `eval.*`;
   the end-to-end pool test runs under it.
"""

from __future__ import annotations

import ast
import inspect
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import eval.gold_loaders as gold_loaders

ROOT = Path(__file__).resolve().parents[2]
NON_EVAL_PACKAGES = ("adapters", "contracts", "core", "engines", "orchestration", "api")
GOLD_ATTRIBUTES = {"closing_paper", "closing_paper_date", "status_guess",
                   "what_closing_paper_shows"}
GOLD_COLUMNS = {"closing_paper_id", "closing_paper_date", "status_guess",
                "what_closing_paper_shows"}


class GoldLeak(AssertionError):
    pass


def gold_reads(source: str) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr in GOLD_ATTRIBUTES:
            found.append(f"line {node.lineno}: .{node.attr}")
        if isinstance(node, ast.Constant) and node.value in GOLD_COLUMNS:
            found.append(f"line {node.lineno}: {node.value!r}")
    return found


def test_the_scanner_catches_a_planted_read() -> None:
    assert gold_reads("x = row.closing_paper_date\n") == ["line 1: .closing_paper_date"]
    assert gold_reads("y = row['status_guess']\n") == ["line 1: 'status_guess'"]
    assert gold_reads("z = row.source_paper\n") == []


def test_no_non_eval_module_reads_a_gold_answer_field() -> None:
    offenders = {}
    for package in NON_EVAL_PACKAGES:
        for path in sorted((ROOT / package).rglob("*.py")):
            reads = gold_reads(path.read_text(encoding="utf-8-sig"))
            if reads:
                offenders[str(path.relative_to(ROOT))] = reads
    assert offenders == {}


def test_the_gap_row_input_carries_no_gold_answer() -> None:
    fields = set(gold_loaders.GapRowInput.__dataclass_fields__)
    assert fields == {"row_id", "source_paper", "gap_quote", "source_year"}
    assert not fields & GOLD_ATTRIBUTES


class _TrapRow(gold_loaders.GapRow):
    def __getattribute__(self, name: str) -> Any:
        if name in GOLD_ATTRIBUTES:
            caller = sys._getframe(1).f_globals.get("__name__", "")
            if not (caller == "eval" or caller.startswith("eval.")):
                raise GoldLeak(f"{caller} read gold field {name}")
        return super().__getattribute__(name)


@pytest.fixture
def gold_trap(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """While active, any GapRow gold answer read from outside eval.* raises GoldLeak."""
    monkeypatch.setattr(gold_loaders, "GapRow", _TrapRow)
    yield


def test_the_trap_raises_outside_eval_and_allows_eval(gold_trap: None, tmp_path: Path) -> None:
    from eval.gold_loaders import GAP_COLUMNS, load_gap_rows

    (tmp_path / "gaprows_x.csv").write_text(
        ",".join(GAP_COLUMNS) + "\n" + 'TX1,X,nlp,arXiv:2005.00001,2020,"A quote of a gap.",'
        '4,EXPLICIT,arXiv:2109.00004,20-09-2021,Shows it.,CLOSED,2,synthetic\n',
        encoding="utf-8")
    (row,) = load_gap_rows(tmp_path).valid
    assert isinstance(row, _TrapRow)
    assert row.gap_quote == "A quote of a gap."  # allowed field
    with pytest.raises(GoldLeak):
        _ = row.closing_paper
    assert inspect.getmodule(gold_loaders.gap_row_input) is gold_loaders
    assert gold_loaders.gap_row_input(tmp_path, "TX1") is not None  # eval code may read
