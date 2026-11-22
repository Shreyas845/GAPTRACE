"""Deterministic ID functions. See docs/PLAN.md section 4.2.

Every ID is a prefix plus the first 16 hex characters of a SHA-256 hash over a
canonical key, except the Run ID, which is a ULID (time-sortable, not hashed).
Re-running a step on the same inputs must always produce the same ID.
"""

from __future__ import annotations

import hashlib
import re

from ulid import ULID

_HEX_LEN = 16


def _digest(canonical_key: str) -> str:
    return hashlib.sha256(canonical_key.encode("utf-8")).hexdigest()[:_HEX_LEN]


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def paper_id(
    doi: str | None = None,
    arxiv_id: str | None = None,
    title: str | None = None,
    year: int | str | None = None,
) -> str:
    """Prefix P-. Canonical key: normalized DOI, else arXiv ID, else normalized title and year."""
    if doi:
        canonical_key = _normalize_text(doi)
    elif arxiv_id:
        canonical_key = _normalize_text(arxiv_id)
    elif title and year is not None:
        canonical_key = f"{_normalize_text(title)}|{year}"
    else:
        raise ValueError("paper_id requires doi, arxiv_id, or (title and year)")
    return f"P-{_digest(canonical_key)}"


def document_id(pdf_bytes: bytes) -> str:
    """Prefix D-. Canonical key: SHA-256 of the PDF bytes."""
    return f"D-{hashlib.sha256(pdf_bytes).hexdigest()[:_HEX_LEN]}"


def chunk_id(
    document_id_: str,
    char_start: int,
    char_end: int,
    chunker_version: str,
) -> str:
    """Prefix C-. Canonical key: document_id, char_start, char_end, chunker_version."""
    canonical_key = f"{document_id_}|{char_start}|{char_end}|{chunker_version}"
    return f"C-{_digest(canonical_key)}"


def evidence_id(
    chunk_id_: str,
    evidence_type: str,
    char_start: int,
    char_end: int,
    extractor_version: str,
) -> str:
    """Prefix E-. Canonical key: chunk_id, evidence_type, char span, extractor_version."""
    canonical_key = f"{chunk_id_}|{evidence_type}|{char_start}-{char_end}|{extractor_version}"
    return f"E-{_digest(canonical_key)}"


def gap_id(evidence_ids: list[str], formation_version: str) -> str:
    """Prefix G-. Canonical key: sorted member evidence IDs and formation_version."""
    canonical_key = ",".join(sorted(evidence_ids)) + f"|{formation_version}"
    return f"G-{_digest(canonical_key)}"


def condition_id(gap_id_: str, text: str, version: str | int) -> str:
    """Prefix K-. Canonical key: gap_id, normalized text, version."""
    canonical_key = f"{gap_id_}|{_normalize_text(text)}|{version}"
    return f"K-{_digest(canonical_key)}"


def run_id() -> str:
    """Prefix R-. A ULID: time-sortable, not hashed."""
    return f"R-{ULID()}"
