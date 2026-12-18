"""Faster snapshot builds without changing what they select (DOMAIN_EXPANSION_LOG, build speed).

The per-host circuit breaker, the per-file time cap, host interleaving, resume (a fetched PDF is
reused without a request), parallel discovery giving the serial order, and the per-domain build
lock. No network: fake HTTP clients and providers.
"""

from __future__ import annotations

import threading
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from adapters.http_client import BytesResult, HttpError
from engines.e2_corpus.pdf_fetch import (
    FetchPolicy,
    PdfCandidate,
    fetch_pdf,
    interleave_by_host,
    is_timeout,
)

PDF = b"%PDF-1.4 test"


def cand(url: str, source: str = "openalex") -> PdfCandidate:
    return PdfCandidate(url, None, source, None, None)


class FakeHttp:
    """get_bytes by host: 'slow' hosts time out, 'sleepy' hosts take 0.1 s, others answer."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, float | None]] = []
        self.lock = threading.Lock()

    def get_bytes(self, url: str, *, max_seconds: float | None = None,
                  **_: Any) -> BytesResult:
        with self.lock:
            self.calls.append((url, max_seconds))
        if "slow." in url:
            raise HttpError(url, None, "download abandoned after 45s (body still arriving)")
        if "sleepy." in url:
            time.sleep(0.1)
            raise HttpError(url, 503, "HTTP 503")
        return BytesResult(content=PDF, status=200, content_type="application/pdf",
                           final_url=url)


def test_the_breaker_skips_a_host_after_three_timeouts(tmp_path: Path) -> None:
    http, policy = FakeHttp(), FetchPolicy(breaker_after=3)
    outs = [fetch_pdf(f"P{i}", [cand(f"https://slow.example/{i}.pdf")], http,  # type: ignore[arg-type]
                      tmp_path, [], policy) for i in range(5)]
    assert [o.status for o in outs] == ["failed"] * 3 + ["skipped_host"] * 2
    assert len(http.calls) == 3                     # no request after the breaker opened
    assert policy.open_hosts() == ["slow.example"]
    assert policy.skipped["slow.example"] == 2
    assert outs[3].attempts == []                   # not stored: a later build may try again


def test_a_skipped_host_falls_back_to_the_next_location(tmp_path: Path) -> None:
    http, policy = FakeHttp(), FetchPolicy(breaker_after=1, prefer_arxiv=False)
    fetch_pdf("P0", [cand("https://slow.example/0.pdf")], http, tmp_path, [],  # type: ignore[arg-type]
              policy)
    out = fetch_pdf("P1", [cand("https://slow.example/1.pdf"),
                           cand("https://ok.example/1.pdf")], http, tmp_path, [],  # type: ignore[arg-type]
                    policy)
    assert out.status == "ok" and out.candidate is not None
    assert out.candidate.pdf_url == "https://ok.example/1.pdf"


def test_only_timeouts_count_toward_the_breaker() -> None:
    assert is_timeout(HttpError("u", None, "ReadTimeout('timed out')"))
    assert is_timeout(HttpError("u", 200, "download abandoned after 45s (body still arriving)"))
    assert not is_timeout(HttpError("u", 404, "HTTP 404"))
    assert not is_timeout(HttpError("u", None, "ConnectError('refused')"))


def test_the_time_cap_bounds_each_file(tmp_path: Path) -> None:
    http, policy = FakeHttp(), FetchPolicy(file_cap_s=0.05, prefer_arxiv=False)
    out = fetch_pdf("P", [cand("https://sleepy.example/a.pdf"),
                          cand("https://ok.example/a.pdf")], http, tmp_path, [],  # type: ignore[arg-type]
                    policy)
    # The first location used the whole cap, so the second was never tried.
    assert out.status == "failed" and [u for u, _ in http.calls] == ["https://sleepy.example/a.pdf"]
    assert http.calls[0][1] is not None and http.calls[0][1] <= 0.05 + 1e-6  # float rounding


def test_the_cap_reaches_the_http_client(tmp_path: Any) -> None:
    import httpx

    from adapters.http_client import CachedHttp

    def slow() -> Any:
        for _ in range(50):
            time.sleep(0.02)
            yield b"%PDF"

    http = CachedHttp(tmp_path, client=httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, content=slow()))), max_download_seconds=60,
        max_retries=0, sleep=lambda s: None)
    started = time.monotonic()
    with pytest.raises(HttpError, match="abandoned after 0s"):
        http.get_bytes("https://slow.example.org/a.pdf", max_seconds=0.1)
    assert time.monotonic() - started < 1.0


def test_arxiv_is_tried_first_and_gets_one_connection() -> None:
    policy = FetchPolicy()
    ordered = policy.order([cand("https://hal.example/a.pdf"),
                            cand("https://arxiv.org/pdf/2101.00001", "arxiv")])
    assert ordered[0].source == "arxiv"
    assert policy.slot("arxiv.org")._value == 1  
    assert policy.slot("hal.example")._value == 2


def test_downloads_are_interleaved_over_hosts() -> None:
    items = ["a1", "a2", "a3", "b1", "c1", "b2"]
    assert interleave_by_host(items, lambda s: s[0]) == ["a1", "b1", "c1", "a2", "b2", "a3"]


def test_resume_reuses_a_fetched_pdf_without_a_request(tmp_path: Path) -> None:
    path = tmp_path / "x.pdf"
    path.write_bytes(PDF)
    http = FakeHttp()
    prior = [{"status": "ok", "file_path": str(path), "document_id": "D-x", "sha256": "s"}]
    out = fetch_pdf("P", [cand("https://ok.example/a.pdf")], http, tmp_path, prior,  # type: ignore[arg-type]
                    FetchPolicy())
    assert out.status == "ok" and out.document_id == "D-x" and http.calls == []


def test_concurrent_fetch_processes_every_paper(monkeypatch: pytest.MonkeyPatch,
                                                tmp_path: Path) -> None:
    from adapters.scholarly import OALocation
    from engines.e2_corpus import build

    recorded: list[tuple[str, str]] = []
    monkeypatch.setattr(build, "_prior_attempts", lambda svc, pid: [])
    monkeypatch.setattr(build, "_record_fetch",
                        lambda svc, p, outcome, st: recorded.append((p.paper_id,
                                                                     outcome.status)))
    def paper(pid: str, url: str | None) -> Any:
        locs = [OALocation(pdf_url=url)] if url else []
        return SimpleNamespace(paper=SimpleNamespace(paper_id=pid, title=pid,
                                                     oa_locations=locs, arxiv_id=None))
    selected = [paper(f"S{i}", f"https://slow.example/{i}.pdf") for i in range(5)] \
        + [paper(f"K{i}", f"https://ok.example/{i}.pdf") for i in range(4)] + [paper("N", None)]
    svc = SimpleNamespace(settings=SimpleNamespace(pdfs_dir=tmp_path), http=FakeHttp(),
                          echo=lambda m: None)
    st = build.BuildState()
    build.fetch_and_parse_concurrent(svc, selected, st, None, 4,  # type: ignore[arg-type]
                                     FetchPolicy(per_host=1, breaker_after=3))
    statuses = dict(recorded)
    assert sorted(statuses) == sorted([f"S{i}" for i in range(5)] + [f"K{i}" for i in range(4)])
    assert all(statuses[f"K{i}"] == "ok" for i in range(4))
    assert [statuses[f"S{i}"] for i in range(5)].count("failed") == 3   # then skipped
    assert st.counts["no_oa_location"] == 1 and st.counts["hosts_skipped_by_breaker"] == 1


def test_the_time_budget_leaves_the_rest_abstract_only(monkeypatch: pytest.MonkeyPatch,
                                                       tmp_path: Path) -> None:
    from adapters.scholarly import OALocation
    from engines.e2_corpus import build

    monkeypatch.setattr(build, "_prior_attempts", lambda svc, pid: [])
    monkeypatch.setattr(build, "_record_fetch", lambda *a: None)
    selected = [SimpleNamespace(paper=SimpleNamespace(
        paper_id=f"P{i}", title="t", arxiv_id=None,
        oa_locations=[OALocation(pdf_url=f"https://ok.example/{i}.pdf")])) for i in range(3)]
    svc = SimpleNamespace(settings=SimpleNamespace(pdfs_dir=tmp_path), http=FakeHttp(),
                          echo=lambda m: None)
    st = build.BuildState()
    build.fetch_and_parse_concurrent(svc, selected, st, -1.0, 2,  # type: ignore[arg-type]
                                     FetchPolicy())
    assert st.counts["pdf_skipped_time_budget"] == 3


class FakeProvider:
    def __init__(self, name: str) -> None:
        self.name = name

    def search(self, query: str, *, year: int | None = None, limit: int = 0,
               **_: Any) -> list[Any]:
        from adapters.scholarly import ScholarlyPaper

        time.sleep(0.001)
        return [ScholarlyPaper(source_key=f"{self.name}:{query}:{year}:{i}",
                               provider=self.name, title=f"{query} {year} {i}", year=year)
                for i in range(2)]


def test_parallel_discovery_keeps_the_serial_order() -> None:
    from engines.e2_corpus import build

    svc = SimpleNamespace(settings=SimpleNamespace(discovery_start_year=2024),
                          profile=SimpleNamespace(discovery_candidates_per_domain=12),
                          openalex=FakeProvider("openalex"), s2=FakeProvider("semantic_scholar"),
                          arxiv=None)
    spec = build.DomainSpec("d", "D", ["q1", "q2"], sources=("openalex", "semantic_scholar"))
    serial = build.discover(svc, spec, build.BuildRequest("d", date(2025, 6, 1), 60),  # type: ignore[arg-type]
                            build.BuildState())
    st = build.BuildState()
    parallel = build.discover(svc, spec, build.BuildRequest(  # type: ignore[arg-type]
        "d", date(2025, 6, 1), 60, parallel_discovery=True), st)
    assert [p.source_key for p in parallel] == [p.source_key for p in serial]
    assert st.counts["discovered_openalex"] == st.counts["discovered_semantic_scholar"] == 8


def test_two_builds_of_one_domain_cannot_run_together(tmp_path: Path) -> None:
    from engines.e2_corpus.domain_snapshot import BuildLocked, build_lock

    with build_lock(tmp_path, "cybersecurity_ml"):
        with build_lock(tmp_path, "iot_edge_smart_energy"):  # another domain is fine
            pass
        with pytest.raises(BuildLocked):
            with build_lock(tmp_path, "cybersecurity_ml"):
                pass
    with build_lock(tmp_path, "cybersecurity_ml"):  # released afterwards
        pass
