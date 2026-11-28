"""Per-key daily quota scheduler (docs/PLAN_ADDENDUM_1.md A4).

Keys are held in memory only. Keys of one provider are handed out round-robin, and a key
that hit a per-minute limit cools down while the next key is tried (Addendum 6 0.6).
Persisted state is keyed by provider, key index and a short SHA-256 fingerprint, so
swapping a key in .env starts a fresh budget and the state file never contains a key.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _utc_now() -> datetime:
    return datetime.now(UTC)


def fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class KeySlot:
    provider: str
    index: int
    fingerprint: str

    @property
    def state_id(self) -> str:
        return f"{self.provider}:{self.index}:{self.fingerprint}"


@dataclass
class _Usage:
    day: str
    requests: int = 0
    tokens: int = 0
    retired: bool = False
    retired_reason: str | None = None


@dataclass(frozen=True)
class _Budget:
    daily_requests: int | None
    daily_tokens: int | None


class QuotaScheduler:
    def __init__(self, state_path: Path | None = None,
                 clock: Callable[[], datetime] = _utc_now,
                 monotonic: Callable[[], float] = time.monotonic) -> None:
        self.state_path = state_path
        self.clock = clock
        self.monotonic = monotonic
        self._cursor: dict[str, int] = {}
        self._cooling: dict[KeySlot, float] = {}
        self._slots: dict[str, list[KeySlot]] = {}
        self._keys: dict[KeySlot, str] = {}
        self._budgets: dict[str, _Budget] = {}
        self._usage: dict[str, _Usage] = self._load()

    def register(self, provider: str, keys: Sequence[str], daily_requests: int | None,
                 daily_tokens: int | None) -> None:
        slots = [KeySlot(provider, i, fingerprint(k)) for i, k in enumerate(keys)]
        self._slots[provider] = slots
        for slot, key in zip(slots, keys, strict=True):
            self._keys[slot] = key
        self._budgets[provider] = _Budget(daily_requests, daily_tokens)

    def key_for(self, slot: KeySlot) -> str:
        return self._keys[slot]

    def acquire(self, provider: str) -> KeySlot | None:
        """The next usable key after the last one handed out (round-robin), skipping
        retired, over-budget and cooling keys."""
        slots = self._slots.get(provider, [])
        start = self._cursor.get(provider, 0)
        now = self.monotonic()
        for k in range(len(slots)):
            slot = slots[(start + k) % len(slots)]
            usage = self._current(slot)
            if usage.retired:
                continue
            if self._over_budget(provider, usage, next_request=True):
                self.retire(slot, "daily_budget")
                continue
            if self._cooling.get(slot, 0.0) > now:
                continue
            self._cursor[provider] = (slot.index + 1) % len(slots)
            return slot
        return None

    def cool(self, slot: KeySlot, seconds: float) -> None:
        """A per-minute limit: skip this key for `seconds` (kept in memory only)."""
        self._cooling[slot] = self.monotonic() + seconds

    def end_cooling(self, provider: str) -> None:
        """After the caller waited out the shortest cooldown, every key may be tried again."""
        for slot in [s for s in self._cooling if s.provider == provider]:
            del self._cooling[slot]

    def cooling_wait(self, provider: str) -> float | None:
        """Seconds until the first cooling, non-retired key of `provider` is usable again;
        None when no key is cooling (all are retired or over budget)."""
        now = self.monotonic()
        waits = [until - now for slot, until in self._cooling.items()
                 if slot.provider == provider and until > now
                 and not self._current(slot).retired]
        return max(0.0, min(waits)) if waits else None

    def record(self, slot: KeySlot, tokens: int) -> None:
        usage = self._current(slot)
        usage.requests += 1
        usage.tokens += tokens
        if self._over_budget(slot.provider, usage, next_request=False):
            usage.retired = True
            usage.retired_reason = "daily_budget"
        self._save()

    def retire(self, slot: KeySlot, reason: str) -> None:
        usage = self._current(slot)
        usage.retired = True
        usage.retired_reason = reason
        self._save()

    def status(self, provider: str) -> list[dict[str, Any]]:
        return [{"index": s.index, **asdict(self._current(s))}
                for s in self._slots.get(provider, [])]

    def _today(self) -> str:
        return self.clock().astimezone(UTC).date().isoformat()

    def _current(self, slot: KeySlot) -> _Usage:
        today = self._today()
        usage = self._usage.get(slot.state_id)
        if usage is None or usage.day != today:
            usage = _Usage(day=today)
            self._usage[slot.state_id] = usage
        return usage

    def _over_budget(self, provider: str, usage: _Usage, *, next_request: bool) -> bool:
        budget = self._budgets.get(provider, _Budget(None, None))
        requests = usage.requests + (1 if next_request else 0)
        if budget.daily_requests is not None and requests > budget.daily_requests:
            return True
        if budget.daily_tokens is not None and usage.tokens >= budget.daily_tokens:
            return True
        return False

    def _load(self) -> dict[str, _Usage]:
        if self.state_path is None or not self.state_path.exists():
            return {}
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        return {k: _Usage(**v) for k, v in raw.items()}

    def _save(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        payload = {k: asdict(v) for k, v in self._usage.items()}
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)
