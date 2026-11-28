"""One GPU user at a time, across processes (D-182).

The laptop has one 8 GB GPU. When a UI job, an eval and a CLI run each sent batches at the
same time, every process slowed down many times over. Each embed, rerank and NLI call on
CUDA now holds this gate: a thread lock inside the process plus an exclusive lock on a file
shared by every process (`.cache/gpu.lock`, or `GAPTRACE_GPU_LOCK`). Calls queue in turn,
batch by batch, so a short UI step waits at most for another process's current batch.
Standard library only (msvcrt on Windows, fcntl elsewhere).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger("gaptrace.gpu")

WAIT_LOG_S = 1.0  # waits longer than this are logged (gpu_wait)


def _lock(fd: int) -> bool:
    if os.name == "nt":
        import msvcrt

        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # type: ignore[attr-defined,unused-ignore]
        return True
    except OSError:
        return False


def _unlock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)  # type: ignore[attr-defined,unused-ignore]


class GpuGate:
    def __init__(self, path: Path, poll_s: float = 0.02) -> None:
        self.path = path
        self.poll_s = poll_s
        self._thread_lock = threading.Lock()
        self.waited_s = 0.0  # total time this gate waited for another holder

    @contextmanager
    def hold(self, what: str = "") -> Iterator[None]:
        started = time.monotonic()
        with self._thread_lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT)
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                while not _lock(fd):
                    time.sleep(self.poll_s)
                waited = time.monotonic() - started
                self.waited_s += waited
                if waited > WAIT_LOG_S:
                    logger.info("gpu_wait", extra={"waited_s": round(waited, 2), "call": what})
                try:
                    yield
                finally:
                    _unlock(fd)
            finally:
                os.close(fd)


_DEFAULT: GpuGate | None = None
_DEFAULT_LOCK = threading.Lock()


def gpu_gate() -> GpuGate:
    """The process-wide gate on the shared lock file."""
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            path = Path(os.environ.get("GAPTRACE_GPU_LOCK", Path(".cache") / "gpu.lock"))
            _DEFAULT = GpuGate(path)
        return _DEFAULT


@contextmanager
def gpu_section(device: str, what: str = "") -> Iterator[None]:
    """Hold the gate on CUDA; no-op on CPU."""
    if device != "cuda":
        yield
        return
    with gpu_gate().hold(what):
        yield
