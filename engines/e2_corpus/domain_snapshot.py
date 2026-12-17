"""Snapshots for the registry's unmeasured domains (docs/DOMAIN_EXPANSION_LOG.md, Phase 2).

The normal corpus build with the registry's spec (arXiv, OpenAlex and Semantic Scholar, arXiv
categories, arXiv-readable papers first), no gold data and no citations, then abstract-only
chunks for members without full text (finish_snapshot). Measured domains (scm, nlp) are refused:
a new snapshot of theirs would change which snapshot routing picks for them.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

from engines.e2_corpus.build import BuildRequest, BuildServices, DomainSpec, build_corpus
from engines.e2_corpus.idea_snapshot import finish_snapshot
from engines.e2_corpus.pdf_fetch import FetchPolicy

ABSTRACT_ONLY_SHARE = 0.5   # more than half the papers abstract-only: evidence_mode abstract_only


def evidence_mode(info: dict[str, Any]) -> str:
    papers = info.get("papers") or 0
    return ("abstract_only" if papers and info.get("abstract_only_papers", 0) / papers
            > ABSTRACT_ONLY_SHARE else "full_text")


class BuildLocked(RuntimeError):
    pass


@contextmanager
def build_lock(lock_dir: Path, domain: str) -> Iterator[None]:
    """One build per domain at a time, across processes: two builds of one domain would write
    the same snapshot. Builds of different domains may run together (their shared HTTP cache
    writes are per-process safe)."""
    from adapters.gpu_gate import _lock, _unlock

    lock_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_dir / f"build-{domain}.lock", os.O_RDWR | os.O_CREAT)
    try:
        if not _lock(fd):
            raise BuildLocked(f"another build of {domain} is running")
        try:
            yield
        finally:
            _unlock(fd)
    finally:
        os.close(fd)


def build_domain_snapshot(svc: BuildServices, spec: DomainSpec, as_of: date, *,
                          limit: int | None = None,
                          fetch_budget_s: float | None = 40 * 60,
                          fetch_workers: int = 6,
                          policy: FetchPolicy | None = None) -> dict[str, Any]:
    """`fetch_workers` > 1 fetches PDFs concurrently under `policy` and searches providers in
    parallel; 1 keeps the serial build. A rerun after an interrupted build reuses the cached
    searches, fetched PDFs and stored parses and only does the missing work."""
    if spec.measured:
        raise ValueError(f"{spec.name} is a measured domain; its snapshots are fixed")
    policy = policy or (FetchPolicy() if fetch_workers > 1 else None)
    req = BuildRequest(spec.name, as_of, limit or spec.target_size, with_citations=False,
                       gold_dir=None, fetch_budget_s=fetch_budget_s,
                       fetch_workers=fetch_workers, fetch_policy=policy,
                       parallel_discovery=fetch_workers > 1)
    started = time.monotonic()
    with build_lock(svc.settings.cache_dir / "locks", spec.name):
        manifest = build_corpus(svc, req, spec=spec)
    counts = manifest["counts"]
    skipped = counts.get("pdf_skipped_time_budget", 0)
    info = finish_snapshot(svc, manifest, "domain_snapshot", {
        "kind": "domain_snapshot", "domain_id": spec.id, "label": spec.label,
        "measured": False, "queries": spec.queries,
        "arxiv_categories": list(spec.arxiv_categories),
        "sources_used": {n: counts.get(f"discovered_{n}", 0) for n in spec.sources},
        "relevant_arxiv": counts.get("relevant_arxiv"),
        "citations": "skipped (domain snapshot)",
        "status": "partial" if skipped else "built",
        "pdf_skipped_time_budget": skipped,
        # Why members have no full text (each such paper is abstract-only in the snapshot).
        "abstract_only_reasons": {k: counts.get(k, 0) for k in (
            "no_oa_location", "pdf_failed", "pdf_skipped_time_budget",
            "pdf_skipped_host_breaker", "parse_quarantined", "parse_failed")},
        "fetch": {"workers": fetch_workers,
                  "per_host": policy.per_host if policy else 1,
                  "host_limits": policy.host_limits if policy else {},
                  "file_cap_s": policy.file_cap_s if policy else None,
                  "breaker_after_timeouts": policy.breaker_after if policy else None,
                  "hosts_skipped_by_breaker": policy.open_hosts() if policy else [],
                  "host_timeouts": dict(policy.timeouts) if policy else {}},
        "build_seconds": round(time.monotonic() - started, 1)})
    info["evidence_mode"] = evidence_mode(info)
    manifest["domain_snapshot"] = info
    finish_meta(svc, manifest)
    return manifest


def finish_meta(svc: BuildServices, manifest: dict[str, Any]) -> None:
    """Write the evidence mode added after finish_snapshot back to the file and the row."""
    import json

    from sqlalchemy.orm import Session

    from core.db.models import SnapshotRow

    sid = manifest["snapshot_id"]
    path = svc.settings.snapshots_dir / sid / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    with Session(svc.engine) as session, session.begin():
        row = session.get(SnapshotRow, sid)
        if row is not None:
            row.manifest = dict(manifest)


__all__ = ["BuildLocked", "build_domain_snapshot", "build_lock", "evidence_mode"]
