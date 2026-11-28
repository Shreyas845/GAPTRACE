"""Builds real HTTP, scholarly and model clients from settings (no network until used)."""

import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from sqlalchemy import Engine

from adapters.embedder import Embedder, SentenceTransformerEmbedder
from adapters.http_client import CachedHttp
from adapters.reranker import CrossEncoderReranker
from adapters.scholarly.crossref import CrossrefClient
from adapters.scholarly.openalex import OpenAlexClient
from adapters.scholarly.semantic_scholar import SemanticScholarClient
from core.config import PROVIDER_NAMES, DepthProfile, Settings
from core.llm import LLMCache, LLMClient, QuotaScheduler, UsageLog
from core.llm.pinning import check_pinned_models
from engines.e2_corpus.build import BuildServices

_HTTP_CLIENTS: list[CachedHttp] = []


def http_totals() -> dict[str, dict[str, int]]:
    """Network requests and cache hits per host, over every client this process made."""
    requests: Counter[str] = Counter()
    hits: Counter[str] = Counter()
    for client in _HTTP_CLIENTS:
        requests.update(client.request_counts)
        hits.update(client.cache_hits)
    return {host: {"requests": requests[host], "cache_hits": hits[host]}
            for host in sorted(set(requests) | set(hits))}


def make_http(settings: Settings, *, cache: bool = True) -> CachedHttp:
    client = _new_http(settings, cache)
    _HTTP_CLIENTS.append(client)
    return client


def _new_http(settings: Settings, cache: bool) -> CachedHttp:
    return CachedHttp(settings.cache_dir / "http" if cache else None,
                      timeout=settings.http_timeout_seconds, max_retries=settings.http_max_retries,
                      backoff_seconds=settings.http_backoff_seconds,
                      min_intervals={"arxiv.org": settings.arxiv_min_interval_seconds,
                                     "api.semanticscholar.org":
                                         settings.semantic_scholar_min_interval_seconds})


def make_scholarly_clients(settings: Settings, http: CachedHttp) -> tuple[
        OpenAlexClient, SemanticScholarClient, CrossrefClient]:
    return (
        OpenAlexClient(http, base_url=settings.openalex_base_url,
                       contact_email=settings.openalex_contact_email,
                       api_key=settings.openalex_api_key.get_secret_value()),
        SemanticScholarClient(http, base_url=settings.semantic_scholar_base_url,
                              api_key=settings.semantic_scholar_api_key.get_secret_value()),
        CrossrefClient(http, base_url=settings.crossref_base_url,
                       contact_email=settings.crossref_contact_email),
    )


_PINS_CHECKED: set[tuple[str, str]] = set()


def make_llm(settings: Settings, *, max_calls: int | None, command: str,
             check_models: bool = True, offline: bool = False) -> LLMClient:
    """The real client: every provider in .env, a disk cache, the quota state file and the
    shared usage ledger. Providers without a key or model are skipped and recorded. Unless
    `check_models` is off, every pinned model is first checked against the provider's model
    list (D-158) and a retired pin stops the command with PinnedModelMissing."""
    configs = [settings.provider_config(n) for n in PROVIDER_NAMES]
    if (local := settings.ollama_config()) is not None:  # D-164, private calls only
        configs.append(local)
    pins = {(c.name, c.model) for c in configs if c.keys and c.model}
    if check_models and not offline and not pins <= _PINS_CHECKED:
        for note in check_pinned_models(configs):
            print(f"Note: {note}", file=sys.stderr)
        _PINS_CHECKED.update(pins)
    return LLMClient(configs,
                     cache=LLMCache(settings.cache_dir),
                     scheduler=QuotaScheduler(state_path=settings.cache_dir / "llm" / "quota.json"),
                     usage=UsageLog(ledger_path=usage_ledger(settings), command=command),
                     timeout=settings.llm_timeout_seconds, max_calls=max_calls,
                     offline=offline)


def usage_ledger(settings: Settings) -> Path:
    return settings.cache_dir / "llm" / "usage.jsonl"


def make_embedder(settings: Settings) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(settings.embedder_model, dim=settings.embedding_dim,
                                       batch_size=settings.embed_batch_size)


def make_reranker(settings: Settings) -> CrossEncoderReranker:
    return CrossEncoderReranker(settings.reranker_model)


def make_build_services(settings: Settings, profile: DepthProfile, *, run_id: str,
                        echo: Callable[[str], None], engine: Engine | None = None,
                        embedder: Embedder | None = None) -> BuildServices:
    """Corpus and pool services (scholarly clients, cached HTTP, arXiv, embedder)."""
    from datetime import date

    from adapters.scholarly.arxiv import ArxivClient
    from core.db import make_engine

    http = make_http(settings)
    openalex, s2, crossref = make_scholarly_clients(settings, http)
    return BuildServices(settings=settings, profile=profile,
                         engine=engine or make_engine(settings.database_url),
                         openalex=openalex, s2=s2, crossref=crossref, http=http,
                         embedder=embedder or make_embedder(settings), echo=echo,
                         today=date.today(), run_id=run_id, arxiv=ArxivClient(http))
