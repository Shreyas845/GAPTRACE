"""Builds real HTTP, scholarly and model clients from settings (no network until used)."""

from collections import Counter
from pathlib import Path

from adapters.embedder import SentenceTransformerEmbedder
from adapters.http_client import CachedHttp
from adapters.reranker import CrossEncoderReranker
from adapters.scholarly.crossref import CrossrefClient
from adapters.scholarly.openalex import OpenAlexClient
from adapters.scholarly.semantic_scholar import SemanticScholarClient
from core.config import PROVIDER_NAMES, Settings
from core.llm import LLMCache, LLMClient, QuotaScheduler, UsageLog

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


def make_llm(settings: Settings, *, max_calls: int | None, command: str) -> LLMClient:
    """The real client: every provider in .env, a disk cache, the quota state file and the
    shared usage ledger. Providers without a key or model are skipped and recorded."""
    return LLMClient([settings.provider_config(n) for n in PROVIDER_NAMES],
                     cache=LLMCache(settings.cache_dir),
                     scheduler=QuotaScheduler(state_path=settings.cache_dir / "llm" / "quota.json"),
                     usage=UsageLog(ledger_path=usage_ledger(settings), command=command),
                     timeout=settings.llm_timeout_seconds, max_calls=max_calls)


def usage_ledger(settings: Settings) -> Path:
    return settings.cache_dir / "llm" / "usage.jsonl"


def make_embedder(settings: Settings) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(settings.embedder_model, dim=settings.embedding_dim,
                                       batch_size=settings.embed_batch_size)


def make_reranker(settings: Settings) -> CrossEncoderReranker:
    return CrossEncoderReranker(settings.reranker_model)
