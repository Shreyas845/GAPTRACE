# Test, Lint, and Type-Check Report

- **Date:** `2026-12-18`
- **Branch:** `phase-5u-ui`
- **Baseline (Phase A check, `2026-12-17`):** `uv run pytest -q` reported `571 passed, 2 deselected in 99.93s (0:01:39)` (`2` live-network tests deselected by pytest defaults).

---

## Latest `pytest` run (`uv run pytest -q`, `2026-12-18`)

- **Command:** `uv run pytest -q`
- **Exit code:** `1`
- **Counts as printed:** `1 failed, 570 passed, 2 deselected in 63.45s (0:01:03)`
- **Failure detail (recorded verbatim; test not altered or weakened):**
  - `FAILED tests/unit/test_build_speedup.py::test_the_time_cap_bounds_each_file`
  - Error: `assert (0.05000000000291038 is not None and 0.05000000000291038 <= 0.05)` (`AssertionError` at `tests\unit\test_build_speedup.py:91`, `2.91e-12 s` over `0.05` from float64 `time.monotonic()` rounding after extended machine uptime).

---

## Lint (`uv run ruff check .`)

- **Command:** `uv run ruff check .`
- **Result:** `Found 130 errors.` (`[*] 1 fixable with --fix.`)
  - All `130` findings occur in untracked `paper\scripts\...` (`E501` line-too-long in `paper\scripts\build_numbers.py`, `paper\scripts\overlap_check.py`, `paper\scripts\verify_refs.py`, etc.).
- **Tracked project code (`uv run ruff check --exclude paper .`):** `All checks passed!` (exit code `0`).

---

## Type Check (`uv run mypy`)

- **Command:** `uv run mypy`
- **Result:** `Success: no issues found in 198 source files` (exit code `0`).
