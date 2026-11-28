"""Measured facts for E7's compute dimension (Addendum 6 B2): read from this machine once
per run, never estimated. Each value is a string so the rules can match its numbers."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _ram_gb() -> float | None:
    if platform.system() == "Windows":
        class _Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = _Status()
        status.dwLength = ctypes.sizeof(_Status)
        kernel32 = ctypes.windll.kernel32
        if kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return float(status.ullTotalPhys) / 2**30
        return None
    sysconf = getattr(os, "sysconf", None)
    try:
        if sysconf is None:
            return None
        return float(sysconf("SC_PAGE_SIZE") * sysconf("SC_PHYS_PAGES")) / 2**30
    except (ValueError, OSError):
        return None


def measure_hardware(disk: Path | None = None) -> dict[str, dict[str, Any]]:
    """key -> {value, unit, how, measured_at}. Keys start with "m:"; a value that cannot be
    read is left out (never guessed)."""
    now = datetime.now(UTC).isoformat(timespec="seconds")
    out: dict[str, dict[str, Any]] = {}

    def put(key: str, value: str, unit: str, how: str) -> None:
        out[key] = {"value": value, "unit": unit, "how": how, "measured_at": now}

    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            put("m:gpu_name", props.name, "", "torch.cuda.get_device_properties(0).name")
            put("m:vram_gb", f"{props.total_memory / 2**30:.1f}", "GB",
                "torch.cuda.get_device_properties(0).total_memory")
        else:
            put("m:gpu_name", "none (CUDA not available)", "", "torch.cuda.is_available()")
    except ImportError:
        pass
    if (ram := _ram_gb()) is not None:
        put("m:ram_gb", f"{ram:.1f}", "GB", "total physical memory (OS)")
    usage = shutil.disk_usage(disk or Path.cwd())
    # Rounded down to a multiple of 50 GB (a true lower bound) so the value, which is part of
    # the E7 prompt, does not drift as runs write files and break the offline replay (D-180).
    put("m:disk_free_gb", str(int(usage.free / 2**30 // 50 * 50)), "GB or more",
        "shutil.disk_usage, rounded down to a multiple of 50 GB")
    put("m:cpu_count", str(os.cpu_count() or 0), "logical CPUs", "os.cpu_count()")
    return out


def fixture_measurements() -> dict[str, dict[str, Any]]:
    """Fixed values for mock runs and tests (flagged by the run's is_mock)."""
    when = "2026-11-28T00:00:00+00:00"
    return {"m:gpu_name": {"value": "NVIDIA RTX A2000 Laptop GPU", "unit": "", "how": "fixture",
                           "measured_at": when},
            "m:vram_gb": {"value": "8.0", "unit": "GB", "how": "fixture", "measured_at": when},
            "m:ram_gb": {"value": "31.7", "unit": "GB", "how": "fixture", "measured_at": when}}
