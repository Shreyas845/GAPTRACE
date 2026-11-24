"""Derived lexical index, fusion and section types (D-034, D-071).

The BM25 index is saved as tokenized text (gzip JSON) and rebuilt in memory with rank_bm25
on load, so the file is plain data (no pickle) and can always be regenerated from Postgres.
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

BM25_FORMAT = "gaptrace-bm25-tokens-1"
RRF_K = 60
CITATION_CONTEXT = "citation_context"

_STOP = frozenset(
    "a an and are as at be but by for from has have in is it its of on or that the their "
    "this to was we were which with our these those can not also than into".split())

_SECTION_TYPES = [
    ("abstract", r"^abstract$"),
    ("limitations", r"limitation"),
    ("future_work", r"future work|future directions|open problems"),
    ("conclusion", r"conclu|summary"),
    ("introduction", r"introduction|motivation"),
    ("related_work", r"related work|background|prior work|literature|preliminar"),
    ("experiments", r"experiment|setup|evaluation|implementation|dataset|benchmark"),
    ("results", r"result|analysis|ablation|findings"),
    ("discussion", r"discussion"),
    ("method", r"method|approach|model|architecture|framework|algorithm|design"),
    ("appendix", r"^appendix|^[a-h](\.\d+)*\s"),
]
_NUMBER_PREFIX = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVX]{1,5}\.)\s+")


def section_type(section: str | None) -> str:
    if not section:
        return "other"
    if section == CITATION_CONTEXT:
        return CITATION_CONTEXT
    name = _NUMBER_PREFIX.sub("", section.strip()).lower()
    for label, pattern in _SECTION_TYPES:
        if re.search(pattern, name):
            return label
    return "other"


def bm25_tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1 and t not in _STOP]


@dataclass
class Bm25Index:
    snapshot_id: str
    chunk_ids: list[str]
    model: BM25Okapi | None

    def scores(self, query: str) -> list[float]:
        if self.model is None:
            return [0.0] * len(self.chunk_ids)
        return [float(s) for s in self.model.get_scores(bm25_tokens(query))]


def save_bm25(path: Path, snapshot_id: str, chunk_ids: Sequence[str],
              tokens: Sequence[Sequence[str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": BM25_FORMAT, "snapshot_id": snapshot_id,
               "chunk_ids": list(chunk_ids), "tokens": [list(t) for t in tokens]}
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    return path


def load_bm25(path: Path) -> Bm25Index:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("format") != BM25_FORMAT:
        raise ValueError(f"{path} is not a {BM25_FORMAT} file")
    tokens = payload["tokens"]
    model = BM25Okapi(tokens) if tokens and any(tokens) else None
    return Bm25Index(payload["snapshot_id"], payload["chunk_ids"], model)


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion; ties broken by the id for determinism."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
