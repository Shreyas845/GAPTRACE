import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from adapters.http_client import CachedHttp, HttpError


class Recorder:
    def __init__(self) -> None:
        self.sleeps: list[float] = []
        self.now = 0.0

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def clock(self) -> float:
        return self.now


def make(tmp_path: Path, handler: object, rec: Recorder, **kw: object) -> CachedHttp:
    client = httpx.Client(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]
    return CachedHttp(tmp_path / "http", client=client, sleep=rec.sleep, clock=rec.clock,
                      backoff_seconds=1.0, max_retries=3, **kw)  # type: ignore[arg-type]


def test_cache_hit_skips_second_request(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, json={"ok": 1})

    http = make(tmp_path, handler, Recorder())
    first = http.get_json("https://api.example.org/works", params={"q": "x"})
    second = http.get_json("https://api.example.org/works", params={"q": "x"})
    assert first.data == second.data == {"ok": 1}
    assert first.from_cache is False and second.from_cache is True
    assert len(calls) == 1


def test_secret_params_and_headers_never_reach_the_cache(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["api_key"] == "very-secret"
        assert request.headers["x-api-key"] == "header-secret"
        return httpx.Response(200, json={"ok": 1})

    http = make(tmp_path, handler, Recorder())
    http.get_json("https://api.example.org/works", params={"q": "x", "api_key": "very-secret"},
                  headers={"x-api-key": "header-secret"}, secret_params=("api_key",))
    stored = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "http").rglob("*.json"))
    assert stored and "very-secret" not in stored and "header-secret" not in stored
    # The same request with a different key value is the same cache entry.
    again = http.get_json("https://api.example.org/works",
                          params={"q": "x", "api_key": "other"}, secret_params=("api_key",))
    assert again.from_cache is True


def test_retries_429_honouring_retry_after_then_succeeds(tmp_path: Path) -> None:
    responses = iter([httpx.Response(429, headers={"Retry-After": "7"}),
                      httpx.Response(503), httpx.Response(200, json={"ok": 2})])
    rec = Recorder()
    http = make(tmp_path, lambda request: next(responses), rec)
    result = http.get_json("https://api.example.org/x")
    assert result.data == {"ok": 2}
    assert rec.sleeps[0] == 7.0  # Retry-After wins over backoff
    assert rec.sleeps[1] == 2.0  # exponential backoff: 1.0 * 2**1


def test_gives_up_after_max_retries_with_http_error(tmp_path: Path) -> None:
    rec = Recorder()
    http = make(tmp_path, lambda request: httpx.Response(500), rec)
    with pytest.raises(HttpError) as info:
        http.get_json("https://api.example.org/x")
    assert info.value.status == 500
    assert len(rec.sleeps) == 3


def test_client_errors_are_not_retried(tmp_path: Path) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(404)

    http = make(tmp_path, handler, Recorder())
    with pytest.raises(HttpError) as info:
        http.get_json("https://api.example.org/missing")
    assert info.value.status == 404 and len(calls) == 1


def test_timeouts_are_retried(tmp_path: Path) -> None:
    attempts: Iterator[Exception | httpx.Response] = iter(
        [httpx.ConnectTimeout("slow"), httpx.Response(200, json={"ok": 3})])

    def handler(request: httpx.Request) -> httpx.Response:
        item = next(attempts)
        if isinstance(item, Exception):
            raise item
        return item

    http = make(tmp_path, handler, Recorder())
    assert http.get_json("https://api.example.org/x").data == {"ok": 3}


def test_per_host_minimum_interval(tmp_path: Path) -> None:
    rec = Recorder()
    http = make(tmp_path, lambda request: httpx.Response(200, content=b"%PDF-1.4"), rec,
                min_intervals={"arxiv.org": 3.0})
    http.get_bytes("https://arxiv.org/pdf/1")
    http.get_bytes("https://arxiv.org/pdf/2")
    http.get_bytes("https://other.example.org/a.pdf")
    assert rec.sleeps == [3.0]


def test_post_json_is_cached_by_body(tmp_path: Path) -> None:
    bodies: list[object] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=[{"id": 1}])

    http = make(tmp_path, handler, Recorder())
    http.post_json("https://api.example.org/batch", {"ids": ["a"]})
    http.post_json("https://api.example.org/batch", {"ids": ["a"]})
    http.post_json("https://api.example.org/batch", {"ids": ["b"]})
    assert bodies == [{"ids": ["a"]}, {"ids": ["b"]}]


def test_a_retry_after_beyond_the_cap_fails_fast_without_waiting(tmp_path: Path) -> None:
    """A daily budget that resets in hours (OpenAlex without a key) must not be retried with
    capped sleeps: that hangs a build for the full retry budget (D-110)."""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429, json={"error": "Rate limit exceeded",
                                         "reason": "daily_budget", "retryAfter": 17749})

    rec = Recorder()
    http = make(tmp_path, handler, rec)
    with pytest.raises(HttpError) as info:
        http.get_json("https://api.example.org/x")
    assert info.value.status == 429 and "17749" in str(info.value)
    assert rec.sleeps == [] and len(calls) == 1


def test_an_offline_host_serves_cached_responses_and_never_sends_requests(
        tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, json={"ok": 1})

    http = make(tmp_path, handler, Recorder())
    http.get_json("https://api.example.org/works", params={"q": "cached"})
    http.offline_hosts.add("api.example.org")
    assert http.get_json("https://api.example.org/works", params={"q": "cached"}).from_cache
    with pytest.raises(HttpError) as info:
        http.get_json("https://api.example.org/works", params={"q": "new"})
    assert info.value.status is None and "offline" in str(info.value)
    assert len(calls) == 1


def test_requests_and_cache_hits_are_counted_per_host(tmp_path: Path) -> None:
    http = make(tmp_path, lambda request: httpx.Response(200, json={"ok": 1}), Recorder())
    http.get_json("https://api.example.org/a")
    http.get_json("https://api.example.org/a")  # cache hit
    http.get_json("https://other.example.org/b")
    assert http.request_counts == {"api.example.org": 1, "other.example.org": 1}
    assert http.cache_hits == {"api.example.org": 1}
