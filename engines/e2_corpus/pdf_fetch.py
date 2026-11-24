"""Open-access PDF acquisition (Phase 2 C, Addendum 2 B3).

Only open-access locations are tried: OpenAlex OA locations first, then arXiv. Paywalls are
never bypassed: a response that is not a PDF (a login page, say) is recorded and skipped.
Files are stored by SHA-256, so the same bytes always give the same document ID, and a
paper whose PDF was already fetched is not downloaded again.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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


def _attempt(paper_id: str, candidate: PdfCandidate, **fields: Any) -> dict[str, Any]:
    return {"paper_id": paper_id, "pdf_url": candidate.pdf_url,
            "landing_url": candidate.landing_url, "source": candidate.source,
            "version_type": candidate.version_type, "license": candidate.license,
            "access_date": datetime.now(UTC), **fields}


def fetch_pdf(paper_id: str, candidates: Sequence[PdfCandidate], http: CachedHttp, pdf_dir: Path,
              existing: Sequence[Mapping[str, Any]]) -> FetchOutcome:
    """Fetch the first candidate that returns a real PDF. `existing` are earlier attempts for
    this paper; an earlier success whose file is still on disk is reused without a request."""
    for prior in existing:
        if prior.get("status") == "ok" and prior.get("file_path") \
                and Path(prior["file_path"]).exists():
            return FetchOutcome("ok", prior.get("document_id"), prior.get("sha256"),
                                Path(prior["file_path"]))
    attempts: list[dict[str, Any]] = []
    for candidate in candidates:
        try:
            result = http.get_bytes(candidate.pdf_url)
        except HttpError as exc:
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
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(result.content)
            tmp.replace(path)
        did = make_document_id(result.content)
        attempts.append(_attempt(paper_id, candidate, status="ok", http_status=result.status,
                                 content_type=result.content_type[:128], sha256=sha,
                                 document_id=did, byte_count=len(result.content),
                                 file_path=str(path)))
        return FetchOutcome("ok", did, sha, path, candidate, attempts)
    return FetchOutcome("failed", attempts=attempts)
