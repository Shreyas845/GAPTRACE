"""Identifier and title normalization shared by provider clients and dedup (B8)."""

import re
import unicodedata

_DOI = re.compile(r"(10\.\d{4,9}/\S+)", re.I)
_ARXIV = re.compile(r"(?:arxiv\.org/(?:abs|pdf)/|arxiv[:.]\s*|^)"
                    r"(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?", re.I)
ARXIV_DOI_PREFIX = "10.48550/arxiv."


def normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    match = _DOI.search(value.strip())
    if not match:
        return None
    return match.group(1).lower().rstrip(".;,")


def extract_arxiv_id(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip()
    if text.lower().startswith(ARXIV_DOI_PREFIX) or "doi.org/10.48550" in text.lower():
        text = text.lower().split("arxiv.", 1)[1]
    match = _ARXIV.search(text)
    return match.group(1) if match else None


def arxiv_doi(arxiv_id: str) -> str:
    return f"{ARXIV_DOI_PREFIX}{arxiv_id.lower()}"


def normalize_title(title: str | None) -> str:
    if not title:
        return ""
    text = unicodedata.normalize("NFKD", title)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text)).strip()


def author_key(name: str) -> str:
    """Normalized family name, used to verify fuzzy title matches."""
    parts = normalize_title(name).split()
    return parts[-1] if parts else ""
