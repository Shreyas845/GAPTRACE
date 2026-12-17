"""Typed settings from the environment and .env (DECISIONS D-051, D-047)."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url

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

    # D-164: an optional local Ollama server for private calls only; off by default.
    ollama_enabled: bool = False
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.2:1b"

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

    # Scholarly APIs (Addendum 2 B4). Contact emails are only sent when set here.
    openalex_api_key: SecretStr = Field(default=SecretStr(""), validation_alias="OPENALEX_API_KEY")
    openalex_contact_email: str = Field(default="", validation_alias="OPENALEX_CONTACT_EMAIL")
    semantic_scholar_api_key: SecretStr = Field(default=SecretStr(""),
                                                validation_alias="SEMANTIC_SCHOLAR_API_KEY")
    crossref_contact_email: str = Field(default="", validation_alias="CROSSREF_CONTACT_EMAIL")
    openalex_base_url: str = "https://api.openalex.org"
    semantic_scholar_base_url: str = "https://api.semanticscholar.org/graph/v1"
    crossref_base_url: str = "https://api.crossref.org"
    http_timeout_seconds: float = 30.0
    http_max_retries: int = 5
    http_backoff_seconds: float = 2.0
    arxiv_min_interval_seconds: float = 3.0
    # Without a key Semantic Scholar mostly answers HTTP 429; use its cached responses only.
    s2_cache_only_without_key: bool = True
    semantic_scholar_min_interval_seconds: float = 1.1

    # Corpus build (Addendum 2 B1-B5)
    domains_file: Path = Path("data/snapshots/domains.yaml")
    snapshots_dir: Path = Path("data/snapshots")
    pdfs_dir: Path = Path("data/pdfs")
    gold_dev_dir: Path = Path("data/gold/dev")
    discovery_start_year: int = 2018
    relevance_min_score: float = 0.45
    oa_share_warn_threshold: float = 0.5
    citations_max_per_paper: int = 1000
    min_chars_per_page: int = 500
    chunk_max_tokens: int = 450
    chunk_overlap_tokens: int = 50
    embed_batch_size: int = 64
    embedder_query_instruction: str = "Represent this sentence for searching relevant passages: "
    targeted_min_rerank_score: float = 0.0
    # D-188: the dense step of closure-pool passages. "exact" filters to the pool first and
    # ranks by exact distance; "ann" is the pre-D-188 query (HNSW may truncate it).
    pool_search: Literal["exact", "ann"] = "exact"
    # Scope guards (docs/PROPOSAL_SCOPE_GUARDS.md; off by default, so stored runs, replays and
    # tests are unchanged). Thresholds are cross-encoder scores, calibrated from past runs in
    # runs/eval_scope/calibration.json (scripts/calibrate_scope_guards.py).
    scope_guards: bool = False
    scope_min_closeness: float = -6.5
    fact_min_relevance: float = -9.5
    # Extra line printed at the top of the report header (empty: none).
    report_label: str = ""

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

    def ollama_config(self) -> ProviderConfig | None:
        """The local Ollama provider when enabled (D-164). Ollama needs no key; the
        placeholder only satisfies the OpenAI-compatible client and is not a secret."""
        if not self.ollama_enabled:
            return None
        return ProviderConfig(name="ollama", base_url=self.ollama_base_url,
                              model=self.ollama_model, keys=[SecretStr("ollama-local")])

    def all_secrets(self) -> list[str]:
        secrets = [k.get_secret_value() for n in PROVIDER_NAMES
                   for k in self.provider_config(n).keys]
        scholarly = [self.openalex_api_key, self.semantic_scholar_api_key]
        return secrets + [s.get_secret_value() for s in scholarly if s.get_secret_value()]

    def public_dict(self) -> dict[str, Any]:
        """Settings without secrets: key values are replaced by their count."""
        data = self.model_dump(mode="json")
        data["database_url"] = make_url(self.database_url).render_as_string(hide_password=True)
        for name in PROVIDER_NAMES:
            data.pop(f"{name}_api_key", None)
            data[f"{name}_key_count"] = len(self.provider_config(name).keys)
        for name in ("openalex_api_key", "semantic_scholar_api_key"):
            data[name] = "set" if getattr(self, name).get_secret_value() else "not set"
        for name in ("openalex_contact_email", "crossref_contact_email"):
            data[name] = "set" if getattr(self, name) else "not set"
        return data


DEPLOYMENT_ONLY = frozenset({"database_url", "runs_dir", "cache_dir", "log_level", "snapshots_dir",
                             "pdfs_dir", "mock_corpus_dir", "domains_file", "gold_dev_dir"})


def config_hash(settings: Settings) -> str:
    """Hash of the settings that can change results; where things are stored does not."""
    data = {k: v for k, v in settings.public_dict().items() if k not in DEPLOYMENT_ONLY}
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@lru_cache
def get_settings() -> Settings:
    env_file = os.environ.get("GAPTRACE_ENV_FILE", ".env")
    return Settings(_env_file=env_file or None)
