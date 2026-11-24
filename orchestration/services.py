"""Builds real HTTP, scholarly and model clients from settings (no network until used)."""

from adapters.embedder import SentenceTransformerEmbedder
from adapters.http_client import CachedHttp
from adapters.reranker import CrossEncoderReranker
from adapters.scholarly.crossref import CrossrefClient
from adapters.scholarly.openalex import OpenAlexClient
from adapters.scholarly.semantic_scholar import SemanticScholarClient
from core.config import Settings


def make_http(settings: Settings, *, cache: bool = True) -> CachedHttp:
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


def make_embedder(settings: Settings) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(settings.embedder_model, dim=settings.embedding_dim,
                                       batch_size=settings.embed_batch_size)


def make_reranker(settings: Settings) -> CrossEncoderReranker:
    return CrossEncoderReranker(settings.reranker_model)
