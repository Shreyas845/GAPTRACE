"""One OpenAI-compatible LLM client for every provider (D-040, D-056, Addendum 3 C2-C6).

Structured output: JSON object responses validated by a Pydantic schema, with one retry
that feeds the validation error back; a second failure raises LLMValidationError so the
caller drops and counts the item. Providers are tried in role order (bulk, long_public,
fallback, second_opinion); private prompts never go to Google AI Studio; a provider
without key or model is skipped and recorded; a server error or timeout falls through to
the next provider. Every real call is cached on disk, metered by the quota scheduler and
counted against an optional per-command call budget. Keys are never logged.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from core.config import ProviderConfig
from core.llm.cache import LLMCache, cache_key
from core.llm.mock import MOCK_MODEL, MOCK_PROVIDER, MockLLM
from core.llm.prompts import Prompt
from core.llm.quota import KeySlot, QuotaScheduler
from core.llm.routing import PRIVATE_ALLOWED, PRIVATE_FORBIDDEN, PRIVATE_ONLY, provider_order
from core.logging import current_run_id, get_logger, log_event

logger = get_logger("llm")

Message = dict[str, str]
MAX_RETRY_AFTER_WAIT = 60.0  # per-minute limits reset within a minute (D-099)
MAX_LAST_PROVIDER_WAITS = 3  # minute windows waited when no other provider may answer (D-179)


class LLMError(RuntimeError):
    pass


class LLMValidationError(LLMError):
    pass


class NoProviderAvailable(LLMError):
    pass


class CallBudgetExhausted(LLMError):
    """The command's --max-calls cap was reached; callers stop and report partial results."""


@dataclass
class LLMResult[T: BaseModel]:
    value: T
    provider: str
    model: str
    prompt_hash: str
    cached: bool
    is_mock: bool
    total_tokens: int = 0
    latency_s: float = 0.0
    prompt_name: str | None = None
    prompt_version: str | None = None
    prompt_sha256: str | None = None


@dataclass
class UsageLog:
    """Per-run usage records, optionally appended to a JSON-lines ledger shared by commands."""

    records: list[dict[str, Any]] = field(default_factory=list)
    ledger_path: Path | None = None
    command: str = ""

    def add(self, **entry: Any) -> None:
        record = {"ts": datetime.now(UTC).isoformat(), "run_id": current_run_id.get(),
                  "command": self.command, **entry}
        self.records.append(record)
        if self.ledger_path is not None:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=str) + "\n")


def prompt_hash(messages: Sequence[Message], schema: type[BaseModel], *, temperature: float,
                max_tokens: int | None, sample_index: int,
                prompt_sha256: str | None = None) -> str:
    payload = {
        "messages": list(messages),
        "schema": schema.model_json_schema(),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "sample_index": sample_index,
        "prompt_sha256": prompt_sha256,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _with_schema_instruction(messages: Sequence[Message],
                             schema: type[BaseModel]) -> list[Message]:
    instruction = ("Return only one JSON object that validates against this JSON schema, "
                   "with no other text:\n" + json.dumps(schema.model_json_schema()))
    return [{"role": "system", "content": instruction}, *messages]


class _InvalidJson(Exception):
    """The provider rejected its own output as invalid JSON (HTTP 400 json_validate_failed)."""


def _error_code(response: httpx.Response) -> str | None:
    """The provider's error code, never its message. Google AI Studio's OpenAI-compatible
    endpoint can send the error object inside a one-item list."""
    try:
        body = response.json()
    except ValueError:
        return None
    if isinstance(body, list):
        body = body[0] if body else None
    error = body.get("error") if isinstance(body, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    return code if isinstance(code, str) and code.replace("_", "").isalnum() else None


class _RateLimited(Exception):
    """kind: "too_large" (the prompt exceeds a per-minute token limit by itself),
    "minute" (a per-minute limit), "daily" (a per-day limit) or "unknown"."""

    def __init__(self, retry_after: float | None, kind: str = "unknown",
                 message: str = "") -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.kind = kind
        self.message = message


_TOO_LARGE = re.compile(r"request too large|too many tokens|context length", re.I)
_DAILY = re.compile(r"per day|\((?:TPD|RPD)\)|daily", re.I)
_MINUTE = re.compile(r"per minute|\((?:TPM|RPM)\)", re.I)


def rate_limit_kind(message: str) -> str:
    if _TOO_LARGE.search(message):
        return "too_large"
    if _DAILY.search(message):
        return "daily"
    if _MINUTE.search(message):
        return "minute"
    return "unknown"


class _ProviderFailed(Exception):
    pass


def _retry_after(response: httpx.Response) -> float | None:
    try:
        return float(response.headers.get("Retry-After", ""))
    except ValueError:
        return None


class LLMClient:
    def __init__(self, providers: Sequence[ProviderConfig], *, cache: LLMCache,
                 scheduler: QuotaScheduler, http: httpx.Client | None = None,
                 mock: MockLLM | None = None, usage: UsageLog | None = None,
                 timeout: float = 60.0, max_calls: int | None = None,
                 sleep: Callable[[float], None] = time.sleep, offline: bool = False) -> None:
        self.providers = {p.name: p for p in providers}
        self.offline = offline  # B5: answer from the cache only, never the network
        self.order = [p.name for p in providers]
        self.cache = cache
        self.scheduler = scheduler
        self.http = http or httpx.Client(timeout=timeout)
        self.mock = mock
        self.usage = usage or UsageLog()
        self.max_calls = max_calls
        self.calls_made = 0
        self.sleep = sleep
        self._skip_recorded: set[str] = set()
        for p in providers:
            scheduler.register(p.name, [k.get_secret_value() for k in p.keys],
                               p.daily_requests, p.daily_tokens)

    @property
    def is_mock(self) -> bool:
        return self.mock is not None

    def _candidates(self, providers: Sequence[str] | None, role: str | None,
                    sensitivity: str, exclude: Sequence[str]) -> list[ProviderConfig]:
        if providers is not None:
            names = [n for n in providers if n not in exclude]
            banned = PRIVATE_FORBIDDEN if sensitivity == "private" else PRIVATE_ONLY
            names = [n for n in names if n not in banned
                     and (sensitivity == "public" or n in PRIVATE_ALLOWED)]
        elif role is not None:
            names = provider_order(role, sensitivity, available=self.order, exclude=exclude)
        else:
            names = provider_order("bulk", sensitivity, available=self.order, exclude=exclude) \
                if sensitivity == "private" else [n for n in self.order
                                                  if n not in exclude and n not in PRIVATE_ONLY]
        usable = []
        for name in names:
            config = self.providers.get(name)
            if config is None:
                continue
            reason = "no key" if not config.keys else "no model" if not config.model else None
            if reason:
                if name not in self._skip_recorded:
                    self._skip_recorded.add(name)
                    self.usage.add(provider=name, skipped=reason)
                    log_event(logger, "llm_provider_skipped", provider=name, reason=reason)
                continue
            usable.append(config)
        return usable

    def structured[T: BaseModel](self, messages: Sequence[Message], schema: type[T], *,
                                 schema_version: str, temperature: float = 0.0,
                                 sample_index: int = 0, max_tokens: int | None = None,
                                 providers: Sequence[str] | None = None,
                                 role: str | None = None, sensitivity: str = "public",
                                 exclude: Sequence[str] = (),
                                 prompt: Prompt | None = None) -> LLMResult[T]:
        full_messages = _with_schema_instruction(messages, schema)
        p_hash = prompt_hash(full_messages, schema, temperature=temperature,
                             max_tokens=max_tokens, sample_index=sample_index,
                             prompt_sha256=prompt.sha256 if prompt else None)
        ident: dict[str, Any] = {"prompt_name": prompt.name if prompt else None,
                 "prompt_version": prompt.version if prompt else None,
                 "prompt_sha256": prompt.sha256 if prompt else None}
        if self.mock is not None:
            return self._mock_result(messages, schema, p_hash, ident)

        usable = self._candidates(providers, role, sensitivity, exclude)
        for config in usable:
            hit = self.cache.get(cache_key(config.name, config.model, p_hash, schema_version))
            if hit is not None:
                value = schema.model_validate_json(hit["content"])
                self._record(config, p_hash, ident, cached=True, tokens=0, latency=0.0,
                             key_index=None)
                return LLMResult(value, config.name, config.model, p_hash, True, False,
                                 **ident)

        if self.offline:
            # Counted as a failed call, so a replay reports every cache miss (B5).
            self.usage.add(provider="offline_cache", model="-", failed="offline_cache_miss",
                           **ident)
            raise NoProviderAvailable("offline mode: no cached answer for this prompt")
        reasons: list[str] = []
        for config in usable:
            waits_left = MAX_LAST_PROVIDER_WAITS if config is usable[-1] else 1
            while True:
                slot = self.scheduler.acquire(config.name)
                if slot is None:
                    wait = self.scheduler.cooling_wait(config.name)
                    if wait is not None and waits_left > 0:
                        # Every key hit its per-minute limit: wait for the first one, once
                        # when another provider can take the call, else up to 3 times.
                        waits_left -= 1
                        self.sleep(min(wait, MAX_RETRY_AFTER_WAIT))
                        self.scheduler.end_cooling(config.name)
                        continue
                    reasons.append(f"{config.name}: " + (
                        "every key rate-limited (per minute)" if wait is not None
                        else "all keys retired or over budget"))
                    break
                started = time.perf_counter()
                try:
                    value, content, tokens = self._call_with_retry(
                        config, slot, full_messages, schema, temperature, max_tokens)
                except _RateLimited as limited:
                    self.usage.add(provider=config.name, model=config.model,
                                   failed=f"http_429_{limited.kind}", key_index=slot.index,
                                   **ident)
                    short = (limited.retry_after is not None
                             and limited.retry_after <= MAX_RETRY_AFTER_WAIT)
                    if limited.kind == "too_large":
                        # The key is fine; this request cannot go to this provider now.
                        reasons.append(f"{config.name}: HTTP 429 {limited.kind}")
                        log_event(logger, "llm_provider_skipped", provider=config.name,
                                  model=config.model, reason=f"429 {limited.kind}",
                                  detail=limited.message[:200])
                        break
                    if limited.kind != "daily" and (short or limited.kind == "minute"):
                        # Cool this key and try the provider's next key; when all are
                        # cooling, the loop above waits once (Addendum 6 0.6).
                        self.scheduler.cool(slot, limited.retry_after if short
                                            and limited.retry_after else MAX_RETRY_AFTER_WAIT)
                        log_event(logger, "llm_key_cooling", provider=config.name,
                                  model=config.model, key_index=slot.index,
                                  reason=f"http_429_{limited.kind}")
                        continue
                    self.scheduler.retire(slot, f"http_429_{limited.kind}")
                    log_event(logger, "llm_key_retired", provider=config.name,
                              model=config.model, key_index=slot.index,
                              reason=f"http_429_{limited.kind}", detail=limited.message[:200])
                    continue
                except _ProviderFailed as failed:
                    self.usage.add(provider=config.name, model=config.model,
                                   failed=str(failed), key_index=slot.index, **ident)
                    reasons.append(f"{config.name}: {failed}")
                    log_event(logger, "llm_provider_failed", provider=config.name,
                              model=config.model, reason=str(failed))
                    break
                latency = time.perf_counter() - started
                self.cache.put(cache_key(config.name, config.model, p_hash, schema_version), {
                    "provider": config.name, "model": config.model, "prompt_hash": p_hash,
                    "schema_version": schema_version, "content": content, **ident})
                self._record(config, p_hash, ident, cached=False, tokens=tokens,
                             latency=latency, key_index=slot.index)
                return LLMResult(value, config.name, config.model, p_hash, False, False,
                                 tokens, latency, **ident)
        detail = "; ".join(reasons) or "no configured provider has a key and a pinned model"
        raise NoProviderAvailable(f"No provider answered ({detail})")

    def _call_with_retry[T: BaseModel](
            self, config: ProviderConfig, slot: KeySlot, messages: list[Message],
            schema: type[T], temperature: float,
            max_tokens: int | None) -> tuple[T, str, int]:
        conversation = list(messages)
        total_tokens = 0
        for attempt in range(2):
            try:
                content, tokens = self._post(config, slot, conversation, temperature,
                                             max_tokens)
            except _InvalidJson:
                # The provider refused output that was not valid JSON (often cut off at
                # max_tokens): ask once for a shorter, complete object (D-181).
                log_event(logger, "llm_validation_failed", provider=config.name,
                          model=config.model, attempt=attempt + 1, errors="json_validate_failed")
                if attempt == 1:
                    break
                conversation = [*messages, {
                    "role": "user", "content": "Your previous output was not valid JSON (it may "
                    "have been cut off). Return a shorter, complete JSON object: fewer or "
                    "shorter items, no other text."}]
                continue
            total_tokens += tokens
            try:
                return schema.model_validate_json(content), content, total_tokens
            except ValidationError as exc:
                log_event(logger, "llm_validation_failed", provider=config.name,
                          model=config.model, attempt=attempt + 1, errors=exc.error_count())
                conversation += [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": "Your output failed validation: "
                     f"{exc.errors(include_url=False, include_input=False)}. "
                     "Return only the corrected JSON object."},
                ]
        raise LLMValidationError(f"{config.name}/{config.model} output failed validation twice")

    def _post(self, config: ProviderConfig, slot: KeySlot, messages: list[Message],
              temperature: float, max_tokens: int | None) -> tuple[str, int]:
        if self.max_calls is not None and self.calls_made >= self.max_calls:
            raise CallBudgetExhausted(f"--max-calls {self.max_calls} reached")
        self.calls_made += 1
        body: dict[str, Any] = {"model": config.model, "messages": messages,
                                "temperature": temperature,
                                "response_format": {"type": "json_object"}}
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        headers = {"Authorization": f"Bearer {self.scheduler.key_for(slot)}"}
        try:
            response = self.http.post(f"{config.base_url.rstrip('/')}/chat/completions",
                                      json=body, headers=headers)
        except httpx.TransportError as exc:
            raise _ProviderFailed(f"transport error {type(exc).__name__}") from exc
        if response.status_code in (413, 429):
            message = response.text[:500]
            kind = "too_large" if response.status_code == 413 else rate_limit_kind(message)
            raise _RateLimited(_retry_after(response), kind, message)
        if response.status_code >= 400:
            self.scheduler.record(slot, tokens=0)
            code = _error_code(response)  # only the code: the body may echo the prompt
            if code == "json_validate_failed":
                raise _InvalidJson(code)
            raise _ProviderFailed(f"HTTP {response.status_code}" + (f" {code}" if code else ""))
        data = response.json()
        tokens = int((data.get("usage") or {}).get("total_tokens") or 0)
        self.scheduler.record(slot, tokens=tokens)
        try:
            return str(data["choices"][0]["message"]["content"] or ""), tokens
        except (KeyError, IndexError, TypeError) as exc:
            raise _ProviderFailed("response had no message content") from exc

    def _record(self, config: ProviderConfig, p_hash: str, ident: dict[str, Any], *,
                cached: bool, tokens: int, latency: float, key_index: int | None) -> None:
        self.usage.add(provider=config.name, model=config.model, prompt_hash=p_hash,
                       cached=cached, total_tokens=tokens, latency_s=round(latency, 3),
                       key_index=key_index, **ident)
        log_event(logger, "llm_call", provider=config.name, model=config.model, cached=cached,
                  total_tokens=tokens, key_index=key_index, prompt=ident.get("prompt_name"))

    def _mock_result[T: BaseModel](self, messages: Sequence[Message], schema: type[T],
                                   p_hash: str, ident: dict[str, Any]) -> LLMResult[T]:
        assert self.mock is not None
        try:
            value = schema.model_validate(self.mock.respond(messages, schema).model_dump())
        except ValidationError as exc:
            raise LLMValidationError(f"mock output failed validation: {exc.error_count()} "
                                     "errors") from exc
        self.usage.add(provider=MOCK_PROVIDER, model=MOCK_MODEL, prompt_hash=p_hash,
                       cached=False, total_tokens=0, latency_s=0.0, key_index=None,
                       is_mock=True, **ident)
        log_event(logger, "llm_call", provider=MOCK_PROVIDER, model=MOCK_MODEL, is_mock=True)
        return LLMResult(value, MOCK_PROVIDER, MOCK_MODEL, p_hash, False, True, **ident)
