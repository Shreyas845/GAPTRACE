from pathlib import Path

from core.llm.quota import QuotaScheduler
from tests.fakes.openai_server import FakeClock


def test_rotates_to_next_key_when_request_budget_is_spent() -> None:
    clock = FakeClock()
    sched = QuotaScheduler(clock=clock)
    sched.register("groq", ["key-a", "key-b"], daily_requests=2, daily_tokens=None)
    first = sched.acquire("groq")
    assert first is not None and first.index == 0
    sched.record(first, tokens=5)
    second = sched.acquire("groq")
    assert second is not None and second.index == 0
    sched.record(second, tokens=5)
    third = sched.acquire("groq")
    assert third is not None and third.index == 1


def test_token_budget_retires_key() -> None:
    sched = QuotaScheduler(clock=FakeClock())
    sched.register("groq", ["key-a", "key-b"], daily_requests=None, daily_tokens=100)
    slot = sched.acquire("groq")
    assert slot is not None
    sched.record(slot, tokens=120)
    nxt = sched.acquire("groq")
    assert nxt is not None and nxt.index == 1


def test_http_429_retires_key_for_the_day_then_resets() -> None:
    clock = FakeClock()
    sched = QuotaScheduler(clock=clock)
    sched.register("groq", ["key-a", "key-b"], daily_requests=None, daily_tokens=None)
    slot = sched.acquire("groq")
    assert slot is not None
    sched.retire(slot, reason="http_429")
    nxt = sched.acquire("groq")
    assert nxt is not None and nxt.index == 1
    clock.advance(days=1)
    again = sched.acquire("groq")
    assert again is not None and again.index == 0


def test_all_keys_retired_returns_none() -> None:
    sched = QuotaScheduler(clock=FakeClock())
    sched.register("groq", ["key-a"], daily_requests=1, daily_tokens=None)
    slot = sched.acquire("groq")
    assert slot is not None
    sched.record(slot, tokens=1)
    assert sched.acquire("groq") is None
    assert sched.acquire("unconfigured-provider") is None


def test_usage_persists_across_instances_without_raw_keys(tmp_path: Path) -> None:
    clock = FakeClock()
    state = tmp_path / "quota.json"
    first = QuotaScheduler(state_path=state, clock=clock)
    first.register("groq", ["raw-key-never-stored"], daily_requests=1, daily_tokens=None)
    slot = first.acquire("groq")
    assert slot is not None
    first.record(slot, tokens=3)
    assert "raw-key-never-stored" not in state.read_text(encoding="utf-8")

    second = QuotaScheduler(state_path=state, clock=clock)
    second.register("groq", ["raw-key-never-stored"], daily_requests=1, daily_tokens=None)
    assert second.acquire("groq") is None


def test_swapping_a_key_in_env_gives_a_fresh_budget(tmp_path: Path) -> None:
    clock = FakeClock()
    state = tmp_path / "quota.json"
    first = QuotaScheduler(state_path=state, clock=clock)
    first.register("groq", ["old-key"], daily_requests=1, daily_tokens=None)
    slot = first.acquire("groq")
    assert slot is not None
    first.record(slot, tokens=1)

    second = QuotaScheduler(state_path=state, clock=clock)
    second.register("groq", ["new-key"], daily_requests=1, daily_tokens=None)
    assert second.acquire("groq") is not None
