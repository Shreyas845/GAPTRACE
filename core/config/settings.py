"""Typed settings from the environment and .env (DECISIONS D-051, D-047)."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from core.config.profiles import PROFILES, DepthProfile, ProfileName

PROVIDER_NAMES = ("groq", "cerebras", "google_ai_studio", "openrouter")

DEFAULT_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "cerebras": "https://api.cerebras.ai/v1",
    "google_ai_studio": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openrouter": "https://openrouter.ai/api/v1",
}


class ProviderConfig(BaseModel):
    """One OpenAI-compatible provider. Keys are SecretStr so they never print."""

    model_config = ConfigDict(frozen=True)

    name: str
    base_url: str
    model: str = ""
    keys: list[SecretStr] = Field(default_factory=list)
    daily_requests: int | None = None
    daily_tokens: int | None = None


def _split_keys(raw: SecretStr) -> list[SecretStr]:
    return [SecretStr(k.strip()) for k in raw.get_secret_value().split(",") if k.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GAPTRACE_", env_file=".env",
                                      env_file_encoding="utf-8", env_ignore_empty=True,
                                      extra="ignore")

    database_url: str = "postgresql+psycopg://gaptrace:gaptrace@localhost:5432/gaptrace"
    profile: ProfileName = "fast"
    embedding_dim: int = 768
    embedder_model: str = "BAAI/bge-base-en-v1.5"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    runs_dir: Path = Path("runs")
    cache_dir: Path = Path(".cache")
    mock_corpus_dir: Path = Path("tests/fixtures/papers")
    log_level: str = "INFO"

    llm_provider_order: str = "groq,cerebras,openrouter"
    llm_long_context_provider: str = "google_ai_studio"
    llm_timeout_seconds: float = 60.0

    groq_api_key: SecretStr = Field(default=SecretStr(""), validation_alias="GROQ_API_KEY")
    cerebras_api_key: SecretStr = Field(default=SecretStr(""), validation_alias="CEREBRAS_API_KEY")
    google_ai_studio_api_key: SecretStr = Field(default=SecretStr(""),
                                                validation_alias="GOOGLE_AI_STUDIO_API_KEY")
    openrouter_api_key: SecretStr = Field(default=SecretStr(""),
                                          validation_alias="OPENROUTER_API_KEY")

    groq_model: str = ""
    cerebras_model: str = ""
    google_ai_studio_model: str = ""
    openrouter_model: str = ""

    groq_base_url: str = DEFAULT_BASE_URLS["groq"]
    cerebras_base_url: str = DEFAULT_BASE_URLS["cerebras"]
    google_ai_studio_base_url: str = DEFAULT_BASE_URLS["google_ai_studio"]
    openrouter_base_url: str = DEFAULT_BASE_URLS["openrouter"]

    groq_daily_requests: int | None = None
    cerebras_daily_requests: int | None = None
    google_ai_studio_daily_requests: int | None = None
    openrouter_daily_requests: int | None = None

    groq_daily_tokens: int | None = None
    cerebras_daily_tokens: int | None = None
    google_ai_studio_daily_tokens: int | None = None
    openrouter_daily_tokens: int | None = None

    @property
    def depth(self) -> DepthProfile:
        return PROFILES[self.profile]

    @property
    def provider_order(self) -> list[str]:
        return [p.strip() for p in self.llm_provider_order.split(",") if p.strip()]

    def provider_config(self, name: str) -> ProviderConfig:
        if name not in PROVIDER_NAMES:
            raise ValueError(f"Unknown provider {name!r}; expected one of {PROVIDER_NAMES}")
        return ProviderConfig(
            name=name,
            base_url=getattr(self, f"{name}_base_url"),
            model=getattr(self, f"{name}_model"),
            keys=_split_keys(getattr(self, f"{name}_api_key")),
            daily_requests=getattr(self, f"{name}_daily_requests"),
            daily_tokens=getattr(self, f"{name}_daily_tokens"),
        )

    def all_secrets(self) -> list[str]:
        return [k.get_secret_value() for n in PROVIDER_NAMES
                for k in self.provider_config(n).keys]

    def public_dict(self) -> dict[str, Any]:
        """Settings without secrets: key values are replaced by their count."""
        data = self.model_dump(mode="json")
        for name in PROVIDER_NAMES:
            data.pop(f"{name}_api_key", None)
            data[f"{name}_key_count"] = len(self.provider_config(name).keys)
        return data


def config_hash(settings: Settings) -> str:
    canonical = json.dumps(settings.public_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@lru_cache
def get_settings() -> Settings:
    env_file = os.environ.get("GAPTRACE_ENV_FILE", ".env")
    return Settings(_env_file=env_file or None)
