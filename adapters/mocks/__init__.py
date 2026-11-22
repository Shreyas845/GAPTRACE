"""Deterministic offline mocks for every adapter. Everything they feed is flagged is_mock."""

import hashlib
import json
import math
import struct
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

from adapters.mocks.text import content_tokens, overlap
from adapters.nli import NLIScores
from adapters.scholarly import ScholarlyPaper, ScholarlySection


class MockNLI:
    model_id = "mock-nli-0"
    is_mock = True

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScores]:
        scores = []
        for premise, hypothesis in pairs:
            entailment = 0.1 + 0.8 * overlap(hypothesis, premise)
            contradiction = 0.05
            scores.append(NLIScores(entailment, 1.0 - entailment - contradiction, contradiction))
        return scores


class MockEmbedder:
    model_id = "mock-embedder-0"
    is_mock = True

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def _vector(self, text: str) -> list[float]:
        values: list[float] = []
        counter = 0
        while len(values) < self.dim:
            block = hashlib.sha256(f"{counter}|{text}".encode()).digest()
            values.extend(x / 2**31 for x in struct.unpack(">8i", block))
            counter += 1
        values = values[: self.dim]
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        return [v / norm for v in values]


class MockReranker:
    model_id = "mock-reranker-0"
    is_mock = True

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [overlap(query, p) for p in passages]


class MockScholarlySource:
    """Serves the synthetic papers in tests/fixtures/papers/*.json."""

    name = "mock_scholarly"
    is_mock = True

    def __init__(self, corpus_dir: Path) -> None:
        self.corpus_dir = corpus_dir
        self._papers: dict[str, ScholarlyPaper] = {}
        self._sections: dict[str, list[ScholarlySection]] = {}
        for path in sorted(corpus_dir.glob("*.json")):
            data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            for raw in data["papers"]:
                paper = ScholarlyPaper(
                    source_key=raw["key"], doi=raw.get("doi"), arxiv_id=raw.get("arxiv_id"),
                    title=raw["title"], authors=raw.get("authors", []), venue=raw.get("venue"),
                    published_date=raw.get("published_date"), date_source="fixture",
                    domain=data["domain"], cites=raw.get("cites", []),
                    role_hint=raw.get("role_hint"))
                self._papers[paper.source_key] = paper
                self._sections[paper.source_key] = [ScholarlySection(**s)
                                                    for s in raw["sections"]]

    def snapshot_id(self) -> str:
        digest = hashlib.sha256()
        for path in sorted(self.corpus_dir.glob("*.json")):
            digest.update(path.read_bytes())
        return f"mock-fixtures-{digest.hexdigest()[:12]}"

    def _visible(self, paper: ScholarlyPaper, until: date) -> bool:
        return paper.published_date is not None and paper.published_date <= until

    def _text(self, key: str) -> str:
        return " ".join([self._papers[key].title, *(s.text for s in self._sections[key])])

    def search(self, query: str, *, until: date, limit: int, domain: str | None = None,
               min_overlap: float = 0.0) -> list[ScholarlyPaper]:
        if not content_tokens(query):
            return []
        scored = [(overlap(query, self._text(k)), k) for k, p in self._papers.items()
                  if self._visible(p, until) and (domain is None or p.domain == domain)]
        ranked = sorted((s for s in scored if s[0] >= min_overlap), key=lambda s: (-s[0], s[1]))
        return [self._papers[k] for _, k in ranked[:limit]]

    def citing_papers(self, source_key: str, *, until: date,
                      limit: int) -> list[ScholarlyPaper]:
        citing = [p for p in self._papers.values()
                  if source_key in p.cites and self._visible(p, until)]
        return sorted(citing, key=lambda p: p.source_key)[:limit]

    def fetch_full_text(self, paper: ScholarlyPaper) -> list[ScholarlySection] | None:
        return self._sections.get(paper.source_key)


__all__ = ["MockEmbedder", "MockNLI", "MockReranker", "MockScholarlySource"]
