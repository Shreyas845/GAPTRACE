"""Addendum 3 C2, C4, C5, C6: prompts, privacy routing, roles, call budget, failover."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, SecretStr

from core.config import ProviderConfig
from core.llm import (
    CallBudgetExhausted,
    LLMCache,
    LLMClient,
    NoProviderAvailable,
    QuotaScheduler,
    UsageLog,
    load_prompt,
    provider_order,
)
from tests.fakes.openai_server import FakeClock, FakeOpenAIServer, chat_response

VALID = json.dumps({"answer": "ok", "score": 1})


class Answer(BaseModel):
    answer: str
    score: int


def cfg(name: str, url: str, keys: tuple[str, ...] = ("k",), model: str = "m") -> ProviderConfig:
    return ProviderConfig(name=name, base_url=url, model=model,
                          keys=[SecretStr(k) for k in keys])


def client(tmp_path: Path, providers: list[ProviderConfig], **kw: Any) -> LLMClient:
    return LLMClient(providers, cache=LLMCache(tmp_path / "cache"),
                     scheduler=QuotaScheduler(clock=FakeClock()), sleep=lambda s: None, **kw)


def ok(key: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    return 200, chat_response(VALID)


PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"


def test_prompts_are_versioned_files_with_a_stable_hash() -> None:
    prompt = load_prompt("smoke", "v1", PROMPT_DIR)
    assert prompt.name == "smoke" and prompt.version == "v1" and len(prompt.sha256) == 64
    assert load_prompt("smoke", "v1", PROMPT_DIR).sha256 == prompt.sha256
    assert "$" not in prompt.render(task="add two and three")
    with pytest.raises(FileNotFoundError):
        load_prompt("smoke", "v999", PROMPT_DIR)


def test_private_calls_never_reach_google_ai_studio() -> None:
    order = provider_order("long_public", "private", available=["groq", "google_ai_studio",
                                                                "openrouter"])
    assert "google_ai_studio" not in order
    public = provider_order("long_public", "public", available=["groq", "google_ai_studio",
                                                                "openrouter"])
    assert public[0] == "google_ai_studio"


@pytest.mark.parametrize("role", ["bulk", "long_public", "fallback", "second_opinion"])
def test_private_calls_never_reach_openrouter_in_any_role(role: str) -> None:
    """D-159: OpenRouter serves free models; idea text (private) never goes there. It stays
    available for gap-verification calls, which are public."""
    names = ["groq", "cerebras", "google_ai_studio", "openrouter"]
    private = provider_order(role, "private", available=names)
    assert "openrouter" not in private and "google_ai_studio" not in private
    assert "openrouter" in provider_order(role, "public", available=names)


def test_private_routing_end_to_end_skips_openrouter_even_when_named(tmp_path: Path) -> None:
    with FakeOpenAIServer(ok) as openrouter, FakeOpenAIServer(lambda k, b: (503, {})) as groq:
        c = client(tmp_path, [cfg("openrouter", openrouter.base_url),
                              cfg("groq", groq.base_url)])
        with pytest.raises(NoProviderAvailable):
            c.structured([{"role": "user", "content": "my private idea"}], Answer,
                         schema_version="s1", providers=["openrouter", "groq"],
                         sensitivity="private")
        with pytest.raises(NoProviderAvailable):
            c.structured([{"role": "user", "content": "my private idea"}], Answer,
                         schema_version="s1", role="fallback", sensitivity="private")
    assert openrouter.requests == []


def test_roles_and_second_opinion_exclusion() -> None:
    names = ["groq", "google_ai_studio", "openrouter"]
    assert provider_order("bulk", "public", available=names)[0] == "groq"
    assert provider_order("fallback", "public", available=names)[0] == "openrouter"
    second = provider_order("second_opinion", "public", available=names, exclude={"openrouter"})
    assert "openrouter" not in second and second


def test_private_routing_end_to_end_skips_google(tmp_path: Path) -> None:
    with FakeOpenAIServer(ok) as google, FakeOpenAIServer(ok) as groq:
        c = client(tmp_path, [cfg("google_ai_studio", google.base_url), cfg("groq", groq.base_url)])
        result = c.structured([{"role": "user", "content": "my private idea"}], Answer,
                              schema_version="s1", role="long_public", sensitivity="private")
    assert result.provider == "groq" and google.requests == []


def test_missing_keys_are_skipped_and_recorded(tmp_path: Path) -> None:
    usage = UsageLog()
    with FakeOpenAIServer(ok) as groq:
        c = client(tmp_path, [cfg("openrouter", groq.base_url, keys=()),
                              cfg("groq", groq.base_url)], usage=usage)
        c.structured([{"role": "user", "content": "x"}], Answer, schema_version="s1",
                     role="fallback")
    skipped = [r for r in usage.records if r.get("skipped")]
    assert skipped and skipped[0]["provider"] == "openrouter" and skipped[0]["skipped"] == "no key"


def test_server_errors_fall_through_to_the_next_provider(tmp_path: Path) -> None:
    with FakeOpenAIServer(lambda k, b: (503, {"error": "busy"})) as busy, \
            FakeOpenAIServer(ok) as healthy:
        c = client(tmp_path, [cfg("google_ai_studio", busy.base_url),
                              cfg("openrouter", healthy.base_url)])
        result = c.structured([{"role": "user", "content": "x"}], Answer, schema_version="s1",
                              role="long_public")
    assert result.provider == "openrouter"


def test_short_retry_after_is_waited_once_before_retiring(tmp_path: Path) -> None:
    replies = iter([(429, {}), (200, chat_response(VALID))])
    waits: list[float] = []

    def handler(key: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return next(replies)

    with FakeOpenAIServer(handler, headers={"Retry-After": "2"}) as server:
        c = LLMClient([cfg("groq", server.base_url)], cache=LLMCache(tmp_path / "c"),
                      scheduler=QuotaScheduler(clock=FakeClock()), sleep=waits.append)
        assert c.structured([{"role": "user", "content": "x"}], Answer,
                            schema_version="s1").value.answer == "ok"
    assert waits == [2.0] and len(server.requests) == 2


def test_call_budget_stops_before_the_cap_is_exceeded(tmp_path: Path) -> None:
    with FakeOpenAIServer(ok) as server:
        c = client(tmp_path, [cfg("groq", server.base_url)], max_calls=2)
        for i in range(2):
            c.structured([{"role": "user", "content": f"q{i}"}], Answer, schema_version="s1")
        c.structured([{"role": "user", "content": "q0"}], Answer, schema_version="s1")  # cached
        with pytest.raises(CallBudgetExhausted):
            c.structured([{"role": "user", "content": "q9"}], Answer, schema_version="s1")
    assert len(server.requests) == 2 and c.calls_made == 2


def test_prompt_identity_is_in_the_cache_key_and_the_result(tmp_path: Path) -> None:
    v1 = load_prompt("smoke", "v1", PROMPT_DIR)
    with FakeOpenAIServer(ok) as server:
        c = client(tmp_path, [cfg("groq", server.base_url)])
        first = c.structured([{"role": "user", "content": "x"}], Answer, schema_version="s1",
                             prompt=v1)
        other = c.structured([{"role": "user", "content": "x"}], Answer, schema_version="s1",
                             prompt=v1.model_copy(update={"sha256": "0" * 64}))
    assert first.prompt_name == "smoke" and first.prompt_version == "v1"
    assert first.prompt_sha256 == v1.sha256
    assert len(server.requests) == 2 and not other.cached


def test_no_provider_available_lists_reasons(tmp_path: Path) -> None:
    with FakeOpenAIServer(lambda k, b: (500, {})) as server:
        c = client(tmp_path, [cfg("groq", server.base_url)])
        with pytest.raises(NoProviderAvailable, match="groq"):
            c.structured([{"role": "user", "content": "x"}], Answer, schema_version="s1")


def test_usage_ledger_appends_json_lines(tmp_path: Path) -> None:
    ledger = tmp_path / "usage.jsonl"
    usage = UsageLog(ledger_path=ledger, command="test")
    with FakeOpenAIServer(ok) as server:
        c = client(tmp_path, [cfg("groq", server.base_url)], usage=usage)
        c.structured([{"role": "user", "content": "x"}], Answer, schema_version="s1")
    lines = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines()]
    assert lines[-1]["provider"] == "groq" and lines[-1]["command"] == "test"
    assert "latency_s" in lines[-1]


def _scheduler_status(c: LLMClient, provider: str) -> list[dict[str, Any]]:
    return c.scheduler.status(provider)


def test_request_too_large_skips_the_provider_without_retiring_the_key(tmp_path: Path) -> None:
    """Groq answers 429 "Request too large ... tokens per minute (TPM)" for a prompt above the
    per-minute token limit; waiting cannot help, the key is fine for smaller prompts."""
    big = (429, {"error": {"message": "Request too large for model `m` on tokens per minute "
                                      "(TPM): Limit 8000, Requested 9100"}})
    with FakeOpenAIServer(lambda key, body: big) as groq, FakeOpenAIServer(ok) as other:
        c = client(tmp_path, [cfg("groq", groq.base_url), cfg("openrouter", other.base_url)])
        result = c.structured([{"role": "user", "content": "x"}], Answer, schema_version="s1")
    assert result.provider == "openrouter" and len(groq.requests) == 1
    assert not _scheduler_status(c, "groq")[0]["retired"]


def test_per_minute_limit_waits_once_then_skips_without_retiring(tmp_path: Path) -> None:
    tpm = (429, {"error": {"message": "Rate limit reached for model `m` on tokens per minute "
                                      "(TPM): Limit 8000, Used 7000, Requested 3000."}})
    waits: list[float] = []
    with FakeOpenAIServer(lambda key, body: tpm, headers={"Retry-After": "45"}) as groq, \
            FakeOpenAIServer(ok) as other:
        c = LLMClient([cfg("groq", groq.base_url), cfg("openrouter", other.base_url)],
                      cache=LLMCache(tmp_path / "c"), scheduler=QuotaScheduler(clock=FakeClock()),
                      sleep=waits.append)
        result = c.structured([{"role": "user", "content": "x"}], Answer, schema_version="s1")
    assert waits == [45.0] and len(groq.requests) == 2
    assert result.provider == "openrouter"
    assert not _scheduler_status(c, "groq")[0]["retired"]


def test_per_day_limit_retires_the_key(tmp_path: Path) -> None:
    tpd = (429, {"error": {"message": "Rate limit reached for model `m` on tokens per day "
                                      "(TPD): Limit 200000, Used 199000"}})
    waits: list[float] = []
    with FakeOpenAIServer(lambda key, body: tpd, headers={"Retry-After": "20"}) as groq:
        c = LLMClient([cfg("groq", groq.base_url)], cache=LLMCache(tmp_path / "c"),
                      scheduler=QuotaScheduler(clock=FakeClock()), sleep=waits.append)
        with pytest.raises(NoProviderAvailable):
            c.structured([{"role": "user", "content": "x"}], Answer, schema_version="s1")
    assert waits == [] and _scheduler_status(c, "groq")[0]["retired"]


def test_rate_limited_and_failed_requests_are_logged_as_failed_attempts(tmp_path: Path) -> None:
    big = (429, {"error": {"message": "Request too large ... tokens per minute (TPM)"}})
    with FakeOpenAIServer(lambda key, body: big) as groq, FakeOpenAIServer(ok) as other:
        c = client(tmp_path, [cfg("groq", groq.base_url), cfg("openrouter", other.base_url)])
        c.structured([{"role": "user", "content": "x"}], Answer, schema_version="s1")
    failed = [u for u in c.usage.records if u.get("failed")]
    assert [(u["provider"], u["failed"]) for u in failed] == [("groq", "http_429_too_large")]


# Addendum 6 0.6: key rotation, and the optional local Ollama provider (D-164).

def test_a_minute_limited_key_hands_over_to_the_next_key_without_waiting(
        tmp_path: Path) -> None:
    tpm = (429, {"error": {"message": "Rate limit reached for model `m` on tokens per minute "
                                      "(TPM): Limit 8000, Used 7000, Requested 3000."}})
    waits: list[float] = []

    def handler(key: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return tpm if key == "k0" else ok(key, body)

    with FakeOpenAIServer(handler) as groq:
        c = LLMClient([cfg("groq", groq.base_url, keys=("k0", "k1"))],
                      cache=LLMCache(tmp_path / "c"), scheduler=QuotaScheduler(clock=FakeClock()),
                      sleep=waits.append)
        result = c.structured([{"role": "user", "content": "x"}], Answer, schema_version="s1")
        c.structured([{"role": "user", "content": "y"}], Answer, schema_version="s1")
    assert result.provider == "groq" and waits == []
    assert [r.key for r in groq.requests] == ["k0", "k1", "k1"]  # k0 cools, k1 serves both
    answered = [u["key_index"] for u in c.usage.records if not u.get("failed")]
    assert answered == [1, 1]


def test_private_calls_alternate_between_keys(tmp_path: Path) -> None:
    with FakeOpenAIServer(ok) as groq:
        c = client(tmp_path, [cfg("groq", groq.base_url, keys=("k0", "k1"))])
        for i in range(4):
            c.structured([{"role": "user", "content": f"idea {i}"}], Answer,
                         schema_version="s1", role="bulk", sensitivity="private")
    assert [r.key for r in groq.requests] == ["k0", "k1", "k0", "k1"]


def test_every_key_minute_limited_waits_once_then_falls_back(tmp_path: Path) -> None:
    tpm = (429, {"error": {"message": "Rate limit reached ... tokens per minute (TPM)"}})
    waits: list[float] = []
    with FakeOpenAIServer(lambda key, body: tpm) as groq, FakeOpenAIServer(ok) as other:
        c = LLMClient([cfg("groq", groq.base_url, keys=("k0", "k1")),
                       cfg("ollama", other.base_url)],
                      cache=LLMCache(tmp_path / "c"), scheduler=QuotaScheduler(clock=FakeClock()),
                      sleep=waits.append)
        result = c.structured([{"role": "user", "content": "x"}], Answer, schema_version="s1",
                              role="bulk", sensitivity="private")
    assert result.provider == "ollama" and len(waits) == 1 and 0 < waits[0] <= 60
    assert sorted(r.key for r in groq.requests) == ["k0", "k0", "k1", "k1"]
    assert not any(s["retired"] for s in _scheduler_status(c, "groq"))



def test_the_last_provider_waits_up_to_three_minute_windows_then_answers(
        tmp_path: Path) -> None:
    # D-179: with no other provider to fall back to (a private call on Groq alone), a
    # per-minute limit is waited out up to MAX_LAST_PROVIDER_WAITS times.
    tpm = (429, {"error": {"message": "Rate limit reached ... tokens per minute (TPM)"}})
    replies = iter([tpm, tpm, tpm, tpm, ok("k", {})])
    waits: list[float] = []
    with FakeOpenAIServer(lambda key, body: next(replies)) as groq:
        c = LLMClient([cfg("groq", groq.base_url, keys=("k0", "k1"))],
                      cache=LLMCache(tmp_path / "c"), scheduler=QuotaScheduler(clock=FakeClock()),
                      sleep=waits.append)
        result = c.structured([{"role": "user", "content": "x"}], Answer, schema_version="s1",
                              role="bulk", sensitivity="private")
    assert result.provider == "groq" and len(waits) == 2 and len(groq.requests) == 5


def test_the_last_provider_gives_up_after_three_waits(tmp_path: Path) -> None:
    tpm = (429, {"error": {"message": "Rate limit reached ... tokens per minute (TPM)"}})
    waits: list[float] = []
    with FakeOpenAIServer(lambda key, body: tpm) as groq:
        c = LLMClient([cfg("groq", groq.base_url, keys=("k0", "k1"))],
                      cache=LLMCache(tmp_path / "c"), scheduler=QuotaScheduler(clock=FakeClock()),
                      sleep=waits.append)
        with pytest.raises(NoProviderAvailable, match="per minute"):
            c.structured([{"role": "user", "content": "x"}], Answer, schema_version="s1",
                         role="bulk", sensitivity="private")
    assert len(waits) == 3 and all(0 < w <= 60 for w in waits) and len(groq.requests) == 8

ALL_WITH_OLLAMA = ["groq", "cerebras", "google_ai_studio", "openrouter", "ollama"]


@pytest.mark.parametrize("role", ["bulk", "long_public", "fallback", "second_opinion"])
def test_ollama_serves_private_calls_only_and_private_never_reaches_google_or_openrouter(
        role: str) -> None:
    private = provider_order(role, "private", available=ALL_WITH_OLLAMA)
    public = provider_order(role, "public", available=ALL_WITH_OLLAMA)
    assert "ollama" in private and "ollama" not in public
    assert not {"google_ai_studio", "openrouter"} & set(private)
    assert private.index("groq") < private.index("ollama")  # Groq first, local fallback


def test_ollama_is_off_by_default_and_never_gets_public_prompts(tmp_path: Path) -> None:
    from core.config import Settings

    assert Settings(_env_file=None).ollama_config() is None
    with FakeOpenAIServer(ok) as local, FakeOpenAIServer(ok) as groq:
        c = client(tmp_path, [cfg("ollama", local.base_url), cfg("groq", groq.base_url)])
        c.structured([{"role": "user", "content": "public gap text"}], Answer,
                     schema_version="s1")
        c.structured([{"role": "user", "content": "public"}], Answer, schema_version="s2",
                     providers=["ollama", "groq"])
        assert local.requests == []
        c.structured([{"role": "user", "content": "my idea"}], Answer, schema_version="s3",
                     providers=["ollama"], sensitivity="private")
    assert len(local.requests) == 1


def test_private_calls_never_reach_cerebras_or_any_unlisted_provider() -> None:
    """B6 (D-174): idea text only to Groq and local providers."""
    for role in ("bulk", "long_public", "fallback", "second_opinion"):
        assert provider_order(role, "private", available=ALL_WITH_OLLAMA + ["newcloud"]) == [
            "groq", "ollama"]
        assert "cerebras" in provider_order(role, "public", available=ALL_WITH_OLLAMA)
