"""Open-access PDF acquisition (Phase 2 C, Addendum 2 B3).

Only open-access locations are tried: OpenAlex OA locations first, then arXiv. Paywalls are
never bypassed: a response that is not a PDF (a login page, say) is recorded and skipped.
Files are stored by SHA-256, so the same bytes always give the same document ID, and a
paper whose PDF was already fetched is not downloaded again.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from adapters.http_client import CachedHttp, HttpError
from adapters.scholarly import OALocation
from contracts.ids import document_id as make_document_id

PDF_MAGIC = b"%PDF"


@dataclass(frozen=True)
class PdfCandidate:
    pdf_url: str
    landing_url: str | None
    source: str
    version_type: str | None
    license: str | None


@dataclass
class FetchOutcome:
    status: str
    document_id: str | None = None
    sha256: str | None = None
    path: Path | None = None
    candidate: PdfCandidate | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)


def pdf_candidates(oa_locations: Sequence[OALocation], arxiv_id: str | None) -> list[PdfCandidate]:
    out: list[PdfCandidate] = []
    for loc in oa_locations:
        if loc.pdf_url and loc.pdf_url not in {c.pdf_url for c in out}:
            out.append(PdfCandidate(loc.pdf_url, loc.landing_url, "openalex", loc.version_type,
                                    loc.license))
    if arxiv_id:
        url = f"https://arxiv.org/pdf/{arxiv_id}"
        if url not in {c.pdf_url for c in out}:
            out.append(PdfCandidate(url, f"https://arxiv.org/abs/{arxiv_id}", "arxiv",
                                    "preprint", None))
    return out


class FetchPolicy:
    """Concurrent-build safeguards for PDF fetching (DOMAIN_EXPANSION_LOG, build speed-up).

    - at most `per_host` downloads at once per host (threads share one policy);
    - each file gets `file_cap_s` seconds over all its candidates and attempts;
    - a per-host circuit breaker: after `breaker_after` timeouts on a host, its remaining
      candidates are skipped for the rest of the build (those papers stay abstract-only);
    - `prefer_arxiv`: an arXiv candidate is tried before other open-access locations.
    Off by default: builds that pass no policy fetch exactly as before."""

    def __init__(self, *, per_host: int = 2, file_cap_s: float = 45.0, breaker_after: int = 3,
                 prefer_arxiv: bool = True,
                 host_limits: Mapping[str, int] | None = None) -> None:
        self.per_host = per_host
        # arXiv asks for one connection at a time (and CachedHttp spaces its requests 3 s).
        self.host_limits = dict(host_limits if host_limits is not None else {"arxiv.org": 1})
        self.file_cap_s = file_cap_s
        self.breaker_after = breaker_after
        self.prefer_arxiv = prefer_arxiv
        self._lock = threading.Lock()
        self._slots: dict[str, threading.Semaphore] = {}
        self.timeouts: Counter[str] = Counter()
        self.skipped: Counter[str] = Counter()

    def order(self, candidates: Sequence[PdfCandidate]) -> list[PdfCandidate]:
        if not self.prefer_arxiv:
            return list(candidates)
        return sorted(candidates, key=lambda c: c.source != "arxiv")  # stable otherwise

    def is_open(self, host: str) -> bool:
        with self._lock:
            return self.timeouts[host] >= self.breaker_after

    def skip(self, host: str) -> None:
        with self._lock:
            self.skipped[host] += 1

    def record_timeout(self, host: str) -> None:
        with self._lock:
            self.timeouts[host] += 1

    def slot(self, host: str) -> threading.Semaphore:
        with self._lock:
            if host not in self._slots:
                self._slots[host] = threading.Semaphore(self.host_limits.get(host,
                                                                             self.per_host))
            return self._slots[host]

    def first_host(self, candidates: Sequence[PdfCandidate]) -> str:
        ordered = self.order(candidates)
        return (urlsplit(ordered[0].pdf_url).hostname or "") if ordered else ""

    def open_hosts(self) -> list[str]:
        with self._lock:
            return sorted(h for h, n in self.timeouts.items() if n >= self.breaker_after)


def interleave_by_host(items: Sequence[Any], host_of: Any) -> list[Any]:
    """Round-robin over hosts (in order of first appearance), keeping each host's order, so
    concurrent workers are not all queued on one host's limit."""
    groups: dict[str, list[Any]] = {}
    for item in items:
        groups.setdefault(host_of(item), []).append(item)
    out: list[Any] = []
    queues = list(groups.values())
    while queues:
        out += [q.pop(0) for q in queues]
        queues = [q for q in queues if q]
    return out


def is_timeout(exc: HttpError) -> bool:
    """A timeout or an abandoned slow download (not an HTTP error status)."""
    text = str(exc)
    return "abandoned" in text or (exc.status is None and "Timeout" in text)


def _attempt(paper_id: str, candidate: PdfCandidate, **fields: Any) -> dict[str, Any]:
    return {"paper_id": paper_id, "pdf_url": candidate.pdf_url,
            "landing_url": candidate.landing_url, "source": candidate.source,
            "version_type": candidate.version_type, "license": candidate.license,
            "access_date": datetime.now(UTC), **fields}


def fetch_pdf(paper_id: str, candidates: Sequence[PdfCandidate], http: CachedHttp, pdf_dir: Path,
              existing: Sequence[Mapping[str, Any]],
              policy: FetchPolicy | None = None) -> FetchOutcome:
    """Fetch the first candidate that returns a real PDF. `existing` are earlier attempts for
    this paper; an earlier success whose file is still on disk is reused without a request
    (so an interrupted build resumes without downloading again). `policy` adds the per-host
    limit, the per-file time cap and the host circuit breaker."""
    for prior in existing:
        if prior.get("status") == "ok" and prior.get("file_path") \
                and Path(prior["file_path"]).exists():
            return FetchOutcome("ok", prior.get("document_id"), prior.get("sha256"),
                                Path(prior["file_path"]))
    attempts: list[dict[str, Any]] = []
    deadline = time.monotonic() + policy.file_cap_s if policy else None
    skipped_host = False
    for candidate in (policy.order(candidates) if policy else candidates):
        host = urlsplit(candidate.pdf_url).hostname or ""
        try:
            if policy is None or deadline is None:
                result = http.get_bytes(candidate.pdf_url)
            else:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                if policy.is_open(host):
                    policy.skip(host)
                    skipped_host = True
                    continue  # not recorded: a later build may try this host again
                with policy.slot(host):
                    result = http.get_bytes(candidate.pdf_url, max_seconds=left)
        except HttpError as exc:
            if policy is not None and is_timeout(exc):
                policy.record_timeout(host)
            attempts.append(_attempt(paper_id, candidate, status="http_error",
                                     http_status=exc.status, error=str(exc)[:500]))
            continue
        if not result.content.lstrip()[:4] == PDF_MAGIC:
            attempts.append(_attempt(paper_id, candidate, status="not_pdf",
                                     http_status=result.status,
                                     content_type=result.content_type[:128]))
            continue
        sha = hashlib.sha256(result.content).hexdigest()
        path = pdf_dir / f"{sha}.pdf"
        if not path.exists():
            pdf_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{sha}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_bytes(result.content)
            try:
                tmp.replace(path)
            except PermissionError:
                # Windows: another thread or process wrote the same bytes (same SHA-256) at
                # the same moment. Its file is identical, so keep it and drop ours.
                tmp.unlink(missing_ok=True)
                if not path.exists():
                    raise
        did = make_document_id(result.content)
        attempts.append(_attempt(paper_id, candidate, status="ok", http_status=result.status,
                                 content_type=result.content_type[:128], sha256=sha,
                                 document_id=did, byte_count=len(result.content),
                                 file_path=str(path)))
        return FetchOutcome("ok", did, sha, path, candidate, attempts)
    return FetchOutcome("skipped_host" if skipped_host and not attempts else "failed",
                        attempts=attempts)
