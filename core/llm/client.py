"""One OpenAI-compatible LLM client for every provider (D-040, D-056).

Structured output: JSON object responses validated by a Pydantic schema, with one
retry on a validation failure. Every real call is cached on disk and metered by the
quota scheduler. Keys are never logged: logs and usage records carry provider,
model and key index only.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from core.config import ProviderConfig
from core.llm.cache import LLMCache, cache_key
from core.llm.mock import MOCK_MODEL, MOCK_PROVIDER, MockLLM
from core.llm.quota import KeySlot, QuotaScheduler
from core.logging import current_run_id, get_logger, log_event

logger = get_logger("llm")

Message = dict[str, str]


class LLMError(RuntimeError):
    pass


class LLMValidationError(LLMError):
    pass


class NoProviderAvailable(LLMError):
    pass


@dataclass
class LLMResult[T: BaseModel]:
    value: T
    provider: str
    model: str
    prompt_hash: str
    cached: bool
    is_mock: bool
    total_tokens: int = 0


@dataclass
class UsageLog:
    records: list[dict[str, Any]] = field(default_factory=list)

    def add(self, **entry: Any) -> None:
        self.records.append({"run_id": current_run_id.get(), **entry})


def prompt_hash(messages: Sequence[Message], schema: type[BaseModel], *, temperature: float,
                max_tokens: int | None, sample_index: int) -> str:
    payload = {
        "messages": list(messages),
        "schema": schema.model_json_schema(),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "sample_index": sample_index,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _with_schema_instruction(messages: Sequence[Message],
                             schema: type[BaseModel]) -> list[Message]:
    instruction = ("Return only one JSON object that validates against this JSON schema, "
                   "with no other text:\n" + json.dumps(schema.model_json_schema()))
    return [{"role": "system", "content": instruction}, *messages]


class _RateLimited(Exception):
    pass


class LLMClient:
    def __init__(self, providers: Sequence[ProviderConfig], *, cache: LLMCache,
                 scheduler: QuotaScheduler, http: httpx.Client | None = None,
                 mock: MockLLM | None = None, usage: UsageLog | None = None,
                 timeout: float = 60.0) -> None:
        self.providers = {p.name: p for p in providers}
        self.order = [p.name for p in providers]
        self.cache = cache
        self.scheduler = scheduler
        self.http = http or httpx.Client(timeout=timeout)
        self.mock = mock
        self.usage = usage or UsageLog()
        for p in providers:
            scheduler.register(p.name, [k.get_secret_value() for k in p.keys],
                               p.daily_requests, p.daily_tokens)

    def structured[T: BaseModel](self, messages: Sequence[Message], schema: type[T], *,
                                 schema_version: str, temperature: float = 0.0,
                                 sample_index: int = 0, max_tokens: int | None = None,
                                 providers: Sequence[str] | None = None) -> LLMResult[T]:
        full_messages = _with_schema_instruction(messages, schema)
        p_hash = prompt_hash(full_messages, schema, temperature=temperature,
                             max_tokens=max_tokens, sample_index=sample_index)
        if self.mock is not None:
            return self._mock_result(messages, schema, p_hash)

        usable = [self.providers[n] for n in (providers or self.order)
                  if n in self.providers and self.providers[n].model and self.providers[n].keys]
        for config in usable:
            hit = self.cache.get(cache_key(config.name, config.model, p_hash, schema_version))
            if hit is not None:
                value = schema.model_validate_json(hit["content"])
                self._record(config, p_hash, cached=True, tokens=0, key_index=None)
                return LLMResult(value, config.name, config.model, p_hash, True, False)

        for config in usable:
            while (slot := self.scheduler.acquire(config.name)) is not None:
                try:
                    value, content, tokens = self._call_with_retry(
                        config, slot, full_messages, schema, temperature, max_tokens)
                except _RateLimited:
                    self.scheduler.retire(slot, "http_429")
                    log_event(logger, "llm_key_retired", provider=config.name,
                              model=config.model, key_index=slot.index, reason="http_429")
                    continue
                self.cache.put(cache_key(config.name, config.model, p_hash, schema_version), {
                    "provider": config.name, "model": config.model, "prompt_hash": p_hash,
                    "schema_version": schema_version, "content": content})
                self._record(config, p_hash, cached=False, tokens=tokens, key_index=slot.index)
                return LLMResult(value, config.name, config.model, p_hash, False, False, tokens)
            log_event(logger, "llm_provider_exhausted", provider=config.name, model=config.model)
        raise NoProviderAvailable("No configured provider has a usable key and pinned model")

    def _call_with_retry[T: BaseModel](
            self, config: ProviderConfig, slot: KeySlot, messages: list[Message],
            schema: type[T], temperature: float,
            max_tokens: int | None) -> tuple[T, str, int]:
        conversation = list(messages)
        total_tokens = 0
        for attempt in range(2):
            content, tokens = self._post(config, slot, conversation, temperature, max_tokens)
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
        body: dict[str, Any] = {"model": config.model, "messages": messages,
                                "temperature": temperature,
                                "response_format": {"type": "json_object"}}
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        headers = {"Authorization": f"Bearer {self.scheduler.key_for(slot)}"}
        response = self.http.post(f"{config.base_url.rstrip('/')}/chat/completions",
                                  json=body, headers=headers)
        if response.status_code == 429:
            raise _RateLimited
        if response.status_code >= 400:
            self.scheduler.record(slot, tokens=0)
            raise LLMError(f"{config.name}/{config.model} returned HTTP {response.status_code}")
        data = response.json()
        tokens = int((data.get("usage") or {}).get("total_tokens") or 0)
        self.scheduler.record(slot, tokens=tokens)
        return str(data["choices"][0]["message"]["content"]), tokens

    def _record(self, config: ProviderConfig, p_hash: str, *, cached: bool, tokens: int,
                key_index: int | None) -> None:
        self.usage.add(provider=config.name, model=config.model, prompt_hash=p_hash,
                       cached=cached, total_tokens=tokens, key_index=key_index)
        log_event(logger, "llm_call", provider=config.name, model=config.model, cached=cached,
                  total_tokens=tokens, key_index=key_index)

    def _mock_result[T: BaseModel](self, messages: Sequence[Message], schema: type[T],
                                   p_hash: str) -> LLMResult[T]:
        assert self.mock is not None
        value = schema.model_validate(self.mock.respond(messages, schema).model_dump())
        self.usage.add(provider=MOCK_PROVIDER, model=MOCK_MODEL, prompt_hash=p_hash,
                       cached=False, total_tokens=0, key_index=None, is_mock=True)
        log_event(logger, "llm_call", provider=MOCK_PROVIDER, model=MOCK_MODEL, is_mock=True)
        return LLMResult(value, MOCK_PROVIDER, MOCK_MODEL, p_hash, False, True)
