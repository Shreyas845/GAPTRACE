import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, SecretStr

from core.config import ProviderConfig
from core.llm import (
    LLMCache,
    LLMClient,
    LLMValidationError,
    MockLLM,
    NoProviderAvailable,
    QuotaScheduler,
    UsageLog,
)
from core.logging import configure_logging, run_context
from tests.fakes.openai_server import FakeClock, FakeOpenAIServer, chat_response

MESSAGES = [{"role": "user", "content": "Summarise the gap."}]


class Answer(BaseModel):
    answer: str
    score: int


VALID = json.dumps({"answer": "ok", "score": 1})


def provider(name: str, base_url: str, keys: list[str], **kw: Any) -> ProviderConfig:
    return ProviderConfig(name=name, base_url=base_url, model=f"model-{name}",
                          keys=[SecretStr(k) for k in keys], **kw)


def make_client(tmp_path: Path, providers: list[ProviderConfig],
                usage: UsageLog | None = None) -> LLMClient:
    return LLMClient(providers, cache=LLMCache(tmp_path / "cache"),
                     scheduler=QuotaScheduler(clock=FakeClock()), usage=usage)


def always(content: str) -> Any:
    return lambda key, body: (200, chat_response(content))


def test_structured_output_is_validated(tmp_path: Path) -> None:
    with FakeOpenAIServer(always(VALID)) as server:
        client = make_client(tmp_path, [provider("a", server.base_url, ["k1"])])
        result = client.structured(MESSAGES, Answer, schema_version="s1")
    assert result.value == Answer(answer="ok", score=1)
    assert result.provider == "a" and result.model == "model-a"
    assert result.cached is False and result.is_mock is False
    body = server.requests[0].body
    assert server.requests[0].path == "/v1/chat/completions"
    assert body["model"] == "model-a"
    assert body["temperature"] == 0.0
    assert body["response_format"] == {"type": "json_object"}


def test_one_retry_on_invalid_output(tmp_path: Path) -> None:
    replies = iter(["not json at all", VALID])
    with FakeOpenAIServer(lambda key, body: (200, chat_response(next(replies)))) as server:
        client = make_client(tmp_path, [provider("a", server.base_url, ["k1"])])
        result = client.structured(MESSAGES, Answer, schema_version="s1")
    assert result.value.answer == "ok"
    assert len(server.requests) == 2
    retry_messages = server.requests[1].body["messages"]
    assert "failed validation" in retry_messages[-1]["content"]


def test_gives_up_after_one_retry(tmp_path: Path) -> None:
    with FakeOpenAIServer(always('{"answer": "missing score"}')) as server:
        client = make_client(tmp_path, [provider("a", server.base_url, ["k1"])])
        with pytest.raises(LLMValidationError):
            client.structured(MESSAGES, Answer, schema_version="s1")
    assert len(server.requests) == 2


def test_cache_hit_skips_the_network_across_client_instances(tmp_path: Path) -> None:
    with FakeOpenAIServer(always(VALID)) as server:
        configs = [provider("a", server.base_url, ["k1"])]
        first = make_client(tmp_path, configs).structured(MESSAGES, Answer, schema_version="s1")
        second = make_client(tmp_path, configs).structured(MESSAGES, Answer, schema_version="s1")
    assert len(server.requests) == 1
    assert first.cached is False and second.cached is True
    assert second.value == first.value


def test_cache_key_covers_schema_version_and_sampling(tmp_path: Path) -> None:
    with FakeOpenAIServer(always(VALID)) as server:
        client = make_client(tmp_path, [provider("a", server.base_url, ["k1"])])
        client.structured(MESSAGES, Answer, schema_version="s1")
        client.structured(MESSAGES, Answer, schema_version="s2")
        client.structured(MESSAGES, Answer, schema_version="s1", temperature=0.5, sample_index=1)
        client.structured(MESSAGES, Answer, schema_version="s1", temperature=0.5, sample_index=2)
        client.structured(MESSAGES, Answer, schema_version="s1", temperature=0.5, sample_index=2)
    assert len(server.requests) == 4


def test_sampling_parameters_are_set_per_call(tmp_path: Path) -> None:
    with FakeOpenAIServer(always(VALID)) as server:
        client = make_client(tmp_path, [provider("a", server.base_url, ["k1"])])
        client.structured(MESSAGES, Answer, schema_version="s1", temperature=0.5, max_tokens=64)
    body = server.requests[0].body
    assert body["temperature"] == 0.5
    assert body["max_tokens"] == 64


def test_http_429_rotates_to_next_key(tmp_path: Path) -> None:
    def handler(key: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if key == "k1":
            return 429, {"error": "rate limited"}
        return 200, chat_response(VALID)

    with FakeOpenAIServer(handler) as server:
        client = make_client(tmp_path, [provider("a", server.base_url, ["k1", "k2"])])
        client.structured(MESSAGES, Answer, schema_version="s1")
        client.structured(MESSAGES, Answer, schema_version="s2")
    assert [r.key for r in server.requests] == ["k1", "k2", "k2"]


def test_falls_back_to_next_provider(tmp_path: Path) -> None:
    with FakeOpenAIServer(lambda key, body: (429, {})) as limited, \
            FakeOpenAIServer(always(VALID)) as healthy:
        client = make_client(tmp_path, [provider("a", limited.base_url, ["k1"]),
                                        provider("b", healthy.base_url, ["k2"])])
        result = client.structured(MESSAGES, Answer, schema_version="s1")
    assert result.provider == "b"


def test_no_provider_available_raises(tmp_path: Path) -> None:
    with FakeOpenAIServer(lambda key, body: (429, {})) as server:
        client = make_client(tmp_path, [provider("a", server.base_url, ["k1", "k2"])])
        with pytest.raises(NoProviderAvailable):
            client.structured(MESSAGES, Answer, schema_version="s1")


def test_provider_without_model_or_keys_is_skipped(tmp_path: Path) -> None:
    with FakeOpenAIServer(always(VALID)) as server:
        unpinned = ProviderConfig(name="a", base_url=server.base_url, model="",
                                  keys=[SecretStr("k1")])
        client = make_client(tmp_path, [unpinned, provider("b", server.base_url, [])])
        with pytest.raises(NoProviderAvailable):
            client.structured(MESSAGES, Answer, schema_version="s1")
    assert server.requests == []


def test_usage_is_logged_per_run_and_keys_never_logged(tmp_path: Path) -> None:
    log_file = tmp_path / "run.log.jsonl"
    configure_logging(log_file=log_file, console=False)
    usage = UsageLog()

    def handler(key: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if key == "secret-key-one":
            return 429, {"error": "rate limited"}
        return 200, chat_response(VALID, total_tokens=42)

    with FakeOpenAIServer(handler) as server, run_context("R-USAGE"):
        client = make_client(tmp_path, [provider("a", server.base_url,
                                                 ["secret-key-one", "secret-key-two"])],
                             usage=usage)
        client.structured(MESSAGES, Answer, schema_version="s1")
        client.structured(MESSAGES, Answer, schema_version="s1")

    failed = [r for r in usage.records if r.get("failed")]
    assert [(r["failed"], r["key_index"]) for r in failed] == [("http_429_unknown", 0)]
    records = [r for r in usage.records if not r.get("failed")]
    assert [r["cached"] for r in records] == [False, True]
    assert records[0]["run_id"] == "R-USAGE"
    assert records[0]["provider"] == "a" and records[0]["model"] == "model-a"
    assert records[0]["total_tokens"] == 42
    log_text = log_file.read_text(encoding="utf-8")
    dumped = json.dumps(records)
    for secret in ("secret-key-one", "secret-key-two"):
        assert secret not in log_text
        assert secret not in dumped
    assert "model-a" in log_text


def test_mock_provider_is_flagged_offline_and_never_cached(tmp_path: Path) -> None:
    mock = MockLLM({Answer: lambda messages: Answer(answer="mocked", score=0)})
    client = LLMClient([], cache=LLMCache(tmp_path / "cache"),
                       scheduler=QuotaScheduler(clock=FakeClock()), mock=mock)
    result = client.structured(MESSAGES, Answer, schema_version="s1")
    assert result.is_mock is True
    assert result.provider == "mock"
    assert result.value.answer == "mocked"
    assert not (tmp_path / "cache").exists() or not any((tmp_path / "cache").rglob("*.json"))


def test_offline_answers_from_the_cache_and_records_each_miss(tmp_path: Path) -> None:
    with FakeOpenAIServer(always(VALID)) as server:
        configs = [provider("a", server.base_url, ["k1"])]
        make_client(tmp_path, configs).structured(MESSAGES, Answer, schema_version="s1")
        usage = UsageLog()
        offline = LLMClient(configs, cache=LLMCache(tmp_path / "cache"),
                            scheduler=QuotaScheduler(clock=FakeClock()), usage=usage,
                            offline=True)
        assert offline.structured(MESSAGES, Answer, schema_version="s1").cached is True
        with pytest.raises(NoProviderAvailable, match="offline"):
            offline.structured(MESSAGES, Answer, schema_version="s2")
    assert len(server.requests) == 1  # the replay never reached the server
    misses = [u for u in usage.records if u.get("failed") == "offline_cache_miss"]
    assert len(misses) == 1


def test_a_json_validate_failed_400_is_retried_once_and_only_its_code_is_kept(
        tmp_path: Path) -> None:
    bad = (400, {"error": {"message": "Failed to generate JSON", "type": "invalid_request_error",
                           "code": "json_validate_failed",
                           "failed_generation": "{\"answer\": \"PRIVATE IDEA TEXT"}})
    replies = iter([bad, (200, chat_response(VALID))])
    with FakeOpenAIServer(lambda key, body: next(replies)) as server:
        client = make_client(tmp_path, [provider("a", server.base_url, ["k1"])])
        result = client.structured(MESSAGES, Answer, schema_version="s1")
    assert result.value.answer == "ok" and len(server.requests) == 2
    retry = server.requests[1].body["messages"][-1]["content"]
    assert "not valid JSON" in retry and "PRIVATE IDEA TEXT" not in retry


def test_other_400s_name_their_code_without_the_body(tmp_path: Path) -> None:
    bad = (400, {"error": {"message": "secret-ish detail", "code": "model_decommissioned"}})
    with FakeOpenAIServer(lambda key, body: bad) as server:
        client = make_client(tmp_path, [provider("a", server.base_url, ["k1"])])
        with pytest.raises(NoProviderAvailable) as exc:
            client.structured(MESSAGES, Answer, schema_version="s1")
    assert "HTTP 400 model_decommissioned" in str(exc.value)
    assert "secret-ish" not in str(exc.value) and len(server.requests) == 1


def test_a_4xx_error_in_a_list_body_is_a_provider_failure_and_the_next_provider_answers(
        tmp_path: Path) -> None:
    """Google AI Studio can wrap its error object in a list; eval-e5 crashed on it with
    AttributeError instead of falling back (2026-12-07)."""
    bad = (400, [{"error": {"code": 400, "message": "secret-ish detail",
                            "status": "INVALID_ARGUMENT"}}])
    good = (200, chat_response(VALID))
    with FakeOpenAIServer(lambda key, body: bad) as first, \
            FakeOpenAIServer(lambda key, body: good) as second:
        client = make_client(tmp_path, [provider("a", first.base_url, ["k1"]),
                                        provider("b", second.base_url, ["k2"])])
        result = client.structured(MESSAGES, Answer, schema_version="s1")
    assert result.value.answer == "ok"
    assert len(first.requests) == 1 and len(second.requests) == 1


def test_an_empty_or_odd_list_error_body_names_no_code(tmp_path: Path) -> None:
    bodies: list[list[object]] = [[], ["text"], [{"error": "plain"}]]
    for odd in bodies:
        def reply(key: str, body: dict[str, Any], odd: list[object] = odd
                  ) -> tuple[int, Any]:
            return 403, odd

        with FakeOpenAIServer(reply) as server:
            client = make_client(tmp_path, [provider("a", server.base_url, ["k1"])])
            with pytest.raises(NoProviderAvailable) as exc:
                client.structured(MESSAGES, Answer, schema_version="s1")
        assert "HTTP 403" in str(exc.value)
