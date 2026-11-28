"""D-182: one GPU user at a time across processes. Two gates on the same lock file stand in
for two processes (each has its own file handle); a real second process checks the same."""

import subprocess
import sys
import threading
import time
from pathlib import Path

from adapters.gpu_gate import GpuGate, gpu_section


def test_two_handles_on_one_lock_file_never_overlap(tmp_path: Path) -> None:
    lock = tmp_path / "gpu.lock"
    a, b = GpuGate(lock), GpuGate(lock)
    spans: list[tuple[str, float, float]] = []

    def work(gate: GpuGate, name: str) -> None:
        for _ in range(3):
            with gate.hold(name):
                start = time.monotonic()
                time.sleep(0.05)
                spans.append((name, start, time.monotonic()))

    threads = [threading.Thread(target=work, args=(g, n)) for g, n in ((a, "a"), (b, "b"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    spans.sort(key=lambda s: s[1])
    assert len(spans) == 6
    assert all(prev[2] <= nxt[1] for prev, nxt in zip(spans, spans[1:], strict=False))


def test_a_second_process_waits_for_the_holder(tmp_path: Path) -> None:
    lock = tmp_path / "gpu.lock"
    code = ("import sys, time; from pathlib import Path; from adapters.gpu_gate import GpuGate\n"
            "g = GpuGate(Path(sys.argv[1])); t = time.monotonic()\n"
            "with g.hold('child'): print(round(time.monotonic() - t, 2))")
    gate = GpuGate(lock)
    with gate.hold("parent"):
        child = subprocess.Popen([sys.executable, "-c", code, str(lock)], stdout=subprocess.PIPE,
                                 text=True, cwd=Path(__file__).resolve().parents[2])
        time.sleep(1.0)
    waited = float(child.communicate(timeout=30)[0].strip())
    assert waited >= 0.5  # it could only start once the parent let go


def test_cpu_work_does_not_take_the_gate(tmp_path: Path, monkeypatch: object) -> None:
    import adapters.gpu_gate as g

    calls: list[str] = []

    class Spy(GpuGate):
        def hold(self, what: str = "") -> object:  # type: ignore[override]
            calls.append(what)
            return super().hold(what)

    g._DEFAULT = Spy(tmp_path / "gpu.lock")
    try:
        with gpu_section("cpu", "x"):
            pass
        with gpu_section("cuda", "y"):
            pass
    finally:
        g._DEFAULT = None
    assert calls == ["y"]
