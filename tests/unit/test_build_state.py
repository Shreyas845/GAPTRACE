from pathlib import Path

from adapters.http_client import CachedHttp, HttpError
from engines.e2_corpus.build import BREAKER_LIMIT, BuildState


def rate_limited() -> HttpError:
    return HttpError("https://api.example.org", 429, "request failed")


def test_provider_disabled_after_consecutive_429s() -> None:
    lines: list[str] = []
    st = BuildState(echo=lines.append)
    for _ in range(BREAKER_LIMIT):
        assert st.allowed("semantic_scholar")
        st.failed("semantic_scholar", rate_limited(), query="q")
    assert not st.allowed("semantic_scholar")
    assert st.counts["skipped_semantic_scholar"] == 1
    assert len(st.provider_failures) == BREAKER_LIMIT and "WARNING" in lines[0]
    assert st.allowed("openalex")


def test_success_resets_and_other_errors_do_not_trip() -> None:
    st = BuildState(echo=lambda line: None)
    st.failed("crossref", rate_limited())
    st.failed("crossref", rate_limited())
    st.ok("crossref")
    st.failed("crossref", rate_limited())
    for _ in range(5):
        st.failed("crossref", HttpError("https://api.example.org", 500, "request failed"))
    assert st.allowed("crossref")


def test_a_disabled_provider_still_serves_the_disk_cache(tmp_path: Path) -> None:
    """D-114: after the breaker trips, cached responses are still used; only network calls
    stop, and each cache miss counts as a skip."""
    http = CachedHttp(tmp_path / "http")
    st = BuildState(echo=lambda line: None, http=http,
                    hosts={"openalex": "api.openalex.org"})
    for _ in range(BREAKER_LIMIT):
        st.failed("openalex", rate_limited())
    assert "openalex" in st.disabled and "api.openalex.org" in http.offline_hosts
    assert st.allowed("openalex")  # cache-only mode, not skipped outright
    st.failed("openalex", HttpError("https://api.openalex.org/works", None,
                                    "offline: provider disabled and no cached response"))
    assert st.counts["skipped_openalex"] == 1
    assert len(st.provider_failures) == BREAKER_LIMIT
