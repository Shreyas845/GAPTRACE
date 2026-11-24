from adapters.http_client import HttpError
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
