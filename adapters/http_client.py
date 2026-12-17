"""httpx with a disk cache, timeouts, retries with exponential backoff, Retry-After and
per-host minimum intervals (docs/PLAN_ADDENDUM_2.md B3, B4).

Secret query parameters and all request headers are excluded from cache keys and from
stored responses, so cached raw responses never contain keys.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_BACKOFF_SECONDS = 120.0
DEFAULT_USER_AGENT = "GapTrace/0.2 (academic research prototype; python-httpx)"


CACHE_REPLACE_TRIES = 5


class HttpError(RuntimeError):
    def __init__(self, url: str, status: int | None, message: str) -> None:
        super().__init__(f"{message} ({status}) for {url}")
        self.url = url
        self.status = status


@dataclass(frozen=True)
class TextResult:
    text: str
    status: int
    from_cache: bool
    fetched_at: str


@dataclass(frozen=True)
class JsonResult:
    data: Any
    status: int
    from_cache: bool
    fetched_at: str


@dataclass(frozen=True)
class BytesResult:
    content: bytes
    status: int
    content_type: str
    final_url: str


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        return max(0.0, (when - datetime.now(UTC)).total_seconds())


def _body_retry_after(response: httpx.Response) -> float | None:
    """Some APIs (OpenAlex) put the wait in the JSON body as retryAfter (seconds)."""
    try:
        data = response.json()
    except ValueError:
        return None
    value = data.get("retryAfter") if isinstance(data, dict) else None
    return float(value) if isinstance(value, int | float) else None


class CachedHttp:
    def __init__(self, cache_dir: Path | None, *, client: httpx.Client | None = None,
                 timeout: float = 30.0, max_retries: int = 5, backoff_seconds: float = 2.0,
                 min_intervals: Mapping[str, float] | None = None,
                 user_agent: str = DEFAULT_USER_AGENT,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 max_download_seconds: float = 120.0) -> None:
        self.cache_dir = cache_dir
        # A binary download (get_bytes: PDFs) is abandoned after this many seconds over all
        # attempts: the read timeout restarts on every chunk, so a server that trickles bytes
        # could otherwise hold a run for half an hour (DOMAIN_EXPANSION_LOG Phase 4).
        self.max_download_seconds = max_download_seconds
        self.client = client or httpx.Client(timeout=timeout, follow_redirects=True,
                                             headers={"User-Agent": user_agent})
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.min_intervals = dict(min_intervals or {})
        self.sleep = sleep
        self.clock = clock
        self._last_request: dict[str, float] = {}
        self._interval_locks: dict[str, threading.Lock] = {}
        self._counts_lock = threading.Lock()
        # Hosts answered from the disk cache only: a miss raises without a request (D-114).
        self.offline_hosts: set[str] = set()
        self.request_counts: Counter[str] = Counter()  # network requests (retries included)
        self.cache_hits: Counter[str] = Counter()

    # -- public API -----------------------------------------------------------------------

    def get_json(self, url: str, *, params: Mapping[str, Any] | None = None,
                 headers: Mapping[str, str] | None = None, secret_params: Sequence[str] = (),
                 use_cache: bool = True) -> JsonResult:
        return self._json("GET", url, params, None, headers, secret_params, use_cache)

    def post_json(self, url: str, body: Any, *, params: Mapping[str, Any] | None = None,
                  headers: Mapping[str, str] | None = None, secret_params: Sequence[str] = (),
                  use_cache: bool = True) -> JsonResult:
        return self._json("POST", url, params, body, headers, secret_params, use_cache)

    def get_text(self, url: str, *, params: Mapping[str, Any] | None = None,
                 headers: Mapping[str, str] | None = None,
                 use_cache: bool = True) -> TextResult:
        """A text body (for example arXiv's Atom XML), cached like JSON responses."""
        key = self._key("GET-TEXT", url, dict(params or {}), None)
        if use_cache and (hit := self._cache_get(key)) is not None:
            self.cache_hits[urlsplit(url).hostname or ""] += 1
            return TextResult(hit["body"], hit["status"], True, hit["fetched_at"])
        if (urlsplit(url).hostname or "") in self.offline_hosts:
            raise HttpError(url, None, "offline: provider disabled and no cached response")
        response = self._send("GET", url, params, None, headers)
        fetched_at = datetime.now(UTC).isoformat()
        if use_cache:
            self._cache_put(key, {"method": "GET", "url": url, "params": dict(params or {}),
                                  "status": response.status_code, "fetched_at": fetched_at,
                                  "body": response.text})
        return TextResult(response.text, response.status_code, False, fetched_at)

    def get_bytes(self, url: str, *, headers: Mapping[str, str] | None = None,
                  max_seconds: float | None = None) -> BytesResult:
        """`max_seconds` (default `max_download_seconds`) bounds the download over all
        attempts."""
        cap = self.max_download_seconds if max_seconds is None else max_seconds
        response = self._send("GET", url, None, None, headers,
                              deadline=time.monotonic() + cap, cap=cap)
        return BytesResult(response.content, response.status_code,
                           response.headers.get("Content-Type", ""), str(response.url))

    # -- internals ------------------------------------------------------------------------

    def _json(self, method: str, url: str, params: Mapping[str, Any] | None, body: Any,
              headers: Mapping[str, str] | None, secret_params: Sequence[str],
              use_cache: bool) -> JsonResult:
        public_params = {k: v for k, v in (params or {}).items() if k not in secret_params}
        key = self._key(method, url, public_params, body)
        if use_cache and (hit := self._cache_get(key)) is not None:
            self.cache_hits[urlsplit(url).hostname or ""] += 1
            return JsonResult(hit["body"], hit["status"], True, hit["fetched_at"])
        if (urlsplit(url).hostname or "") in self.offline_hosts:
            raise HttpError(url, None, "offline: provider disabled and no cached response")
        response = self._send(method, url, params, body, headers)
        try:
            data = response.json()
        except ValueError as exc:
            raise HttpError(url, response.status_code, "response was not JSON") from exc
        fetched_at = datetime.now(UTC).isoformat()
        if use_cache:
            self._cache_put(key, {"method": method, "url": url, "params": public_params,
                                  "request_body": body, "status": response.status_code,
                                  "fetched_at": fetched_at, "body": data})
        return JsonResult(data, response.status_code, False, fetched_at)

    def _send(self, method: str, url: str, params: Mapping[str, Any] | None, body: Any,
              headers: Mapping[str, str] | None,
              deadline: float | None = None, cap: float | None = None) -> httpx.Response:
        host = urlsplit(url).hostname or ""
        last_status: int | None = None
        for attempt in range(self.max_retries + 1):
            if deadline is not None and time.monotonic() > deadline:
                raise HttpError(url, last_status, f"download abandoned after "
                                f"{cap or self.max_download_seconds:.0f}s")
            self._respect_interval(host)
            with self._counts_lock:
                self.request_counts[host] += 1
            try:
                response = (self.client.request(method, url, params=params, json=body,
                                                headers=dict(headers or {}))
                            if deadline is None else
                            self._stream(method, url, params, headers, deadline,
                                         cap or self.max_download_seconds))
            except httpx.TransportError as exc:
                last_status = None
                if attempt == self.max_retries:
                    raise HttpError(url, None, f"transport error: {type(exc).__name__}") from exc
                self.sleep(self._backoff(attempt))
                continue
            if response.status_code < 400:
                return response
            last_status = response.status_code
            if response.status_code not in RETRY_STATUSES or attempt == self.max_retries:
                break
            wait = _retry_after(response)
            if wait is None:
                wait = _body_retry_after(response)
            if wait is not None and wait > MAX_BACKOFF_SECONDS:
                raise HttpError(url, last_status, f"server asks to retry after {wait:.0f}s, "
                                f"beyond the {MAX_BACKOFF_SECONDS:.0f}s cap; not waiting")
            delay = wait if wait is not None else self._backoff(attempt)
            self.sleep(min(MAX_BACKOFF_SECONDS, delay))
        raise HttpError(url, last_status, "request failed")

    def _stream(self, method: str, url: str, params: Mapping[str, Any] | None,
                headers: Mapping[str, str] | None, deadline: float,
                cap: float) -> httpx.Response:
        """The body read in chunks, abandoned once `deadline` passes."""
        with self.client.stream(method, url, params=params,
                                headers=dict(headers or {})) as r:
            buf = bytearray()
            for chunk in r.iter_bytes():
                buf += chunk
                if time.monotonic() > deadline:
                    raise HttpError(url, r.status_code, f"download abandoned after "
                                    f"{cap:.0f}s (body still arriving)")
            # The bytes are already decoded, so the transfer headers no longer apply: kept,
            # a "Content-Encoding: gzip" body was decoded twice (DecodingError, step-4 rerun).
            plain = [(k, v) for k, v in r.headers.multi_items()
                     if k.lower() not in ("content-encoding", "content-length",
                                          "transfer-encoding")]
            return httpx.Response(r.status_code, headers=plain, content=bytes(buf),
                                  request=r.request)

    def _backoff(self, attempt: int) -> float:
        return min(MAX_BACKOFF_SECONDS, self.backoff_seconds * 2 ** attempt)

    def _respect_interval(self, host: str) -> None:
        """Per-host spacing. Threads of one process (concurrent PDF fetching) share it: the
        check, the wait and the stamp happen under one lock per host."""
        interval = next((v for h, v in self.min_intervals.items()
                         if host == h or host.endswith("." + h)), None)
        if interval is None:
            return
        with self._counts_lock:
            lock = self._interval_locks.setdefault(host, threading.Lock())
        with lock:
            last = self._last_request.get(host)
            now = self.clock()
            if last is not None and now - last < interval:
                self.sleep(interval - (now - last))
            self._last_request[host] = self.clock()

    @staticmethod
    def _key(method: str, url: str, params: Mapping[str, Any], body: Any) -> str:
        canonical = json.dumps([method, url, sorted((k, str(v)) for k, v in params.items()),
                                body], sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / key[:2] / f"{key}.json"

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        if self.cache_dir is None or not self._path(key).exists():
            return None
        try:
            data: dict[str, Any] = json.loads(self._path(key).read_text(encoding="utf-8"))
        except (OSError, ValueError):  # another process is replacing it: a cache miss
            return None
        return data

    def _cache_put(self, key: str, entry: dict[str, Any]) -> None:
        """Atomic write. Several processes share the cache (a run, the UI, a corpus build),
        so the temporary name is per process and thread, and on Windows a replace that meets
        a reader retries briefly; if it still fails the entry is not cached (the response is
        already in hand), instead of failing the caller."""
        if self.cache_dir is None:
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
        for attempt in range(CACHE_REPLACE_TRIES):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(0.05 * (attempt + 1))
        with contextlib.suppress(OSError):
            tmp.unlink()
