"""E3 snapshot landscape: descriptive statistics of a stored corpus snapshot.

Everything here is a count, a share or a distribution of what the snapshot holds. Nothing
is a score of an idea, a gap or a paper, and nothing ranks research directions (CLAUDE.md
2.1 rule 4). TF-IDF terms are computed here without new dependencies (D-108).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from core.db.models import PaperMetadataRow, PaperRecordRow, SnapshotPaperRow, SnapshotRow

VERSION = "e3-snapshot/0.1"
LABEL = ("DESCRIPTIVE ONLY: counts and distributions of what this snapshot contains. "
         "No score, ranking or judgment of any idea, gap or paper.")
TOP_TERMS = 20
MIN_TERM_DOCS = 2
CITATION_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("0", 0, 0), ("1-9", 1, 9), ("10-99", 10, 99), ("100-999", 100, 999),
    ("1000+", 1000, None))

_TOKEN = re.compile(r"[a-z][a-z0-9\-]{2,}")
STOPWORDS = frozenset("""
about above across after again against all also among an and any are around as at based be
been before being below between both but by can could data did do does done during each
either et etc for from further had has have having here how however i if in into is it its
itself large learning may method methods model models more most much new not of on one only
or other our out over paper per proposed propose provide results show shows such than that
the their them then there these they this those three through thus to two under up use used
uses using via was we well were what when where whether which while who will with within
without would yet approach approaches study studies work task tasks performance problem
problems present presents existing first second however recent recently often many several
including include includes significant significantly various different number high low
""".split())


@dataclass(frozen=True)
class LandscapePaper:
    paper_id: str
    year: int | None
    providers: frozenset[str]
    open_access: bool
    citation_count: int | None
    text: str
    forced: bool = False
    oa_pdf: bool = False


def tokens(text: str) -> list[str]:
    return [t.strip("-") for t in _TOKEN.findall(text.lower())
            if t.strip("-") and t.strip("-") not in STOPWORDS]


def top_tfidf_terms(texts: Sequence[str], k: int = TOP_TERMS,
                    min_docs: int = MIN_TERM_DOCS) -> list[dict[str, Any]]:
    """Summed L2-normalised TF-IDF per term over the documents (smooth idf, as in the usual
    definition idf = ln((1 + N) / (1 + df)) + 1). Terms in fewer than `min_docs` documents
    are left out so one paper cannot dominate."""
    docs = [Counter(tokens(t)) for t in texts]
    docs = [d for d in docs if d]
    n = len(docs)
    if not n:
        return []
    df: Counter[str] = Counter()
    for d in docs:
        df.update(d.keys())
    idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
    total: dict[str, float] = {}
    for d in docs:
        weights = {t: c * idf[t] for t, c in d.items()}
        norm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
        for t, w in weights.items():
            total[t] = total.get(t, 0.0) + w / norm
    ranked = sorted((t for t in total if df[t] >= min_docs), key=lambda t: (-total[t], t))
    return [{"term": t, "tfidf_sum": round(total[t], 4), "documents": df[t]}
            for t in ranked[:k]]


def _quantile(values: Sequence[int], q: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))


def citation_distribution(counts: Sequence[int | None]) -> dict[str, Any]:
    known = [c for c in counts if c is not None]
    buckets = {name: sum(1 for c in known if c >= lo and (hi is None or c <= hi))
               for name, lo, hi in CITATION_BUCKETS}
    out: dict[str, Any] = {"papers_with_count": len(known),
                           "papers_without_count": len(counts) - len(known),
                           "buckets": buckets}
    if known:
        out["quantiles"] = {name: _quantile(known, q) for name, q in
                            (("min", 0.0), ("p25", 0.25), ("median", 0.5), ("p75", 0.75),
                             ("p90", 0.9), ("max", 1.0))}
    return out


def describe_snapshot(papers: Sequence[LandscapePaper], *,
                      snapshot_id: str | None = None) -> dict[str, Any]:
    years = Counter(str(p.year) if p.year else "unknown" for p in papers)
    mix = Counter("+".join(sorted(p.providers)) or "unknown" for p in papers)
    oa = sum(p.open_access for p in papers)
    return {
        "label": LABEL,
        "version": VERSION,
        "snapshot_id": snapshot_id,
        "papers": len(papers),
        "gold_forced_papers": sum(p.forced for p in papers),
        "papers_per_year": dict(sorted(years.items())),
        "source_mix": dict(sorted(mix.items())),
        "open_access": {"papers": oa, "share": round(oa / len(papers), 4) if papers else None,
                        "with_oa_pdf_url": sum(p.oa_pdf for p in papers),
                        "definition": "any open-access location reported by a provider"},
        "top_terms_tfidf": top_tfidf_terms([p.text for p in papers]),
        "citation_count_distribution": citation_distribution(
            [p.citation_count for p in papers]),
        "notes": ["Citation counts are the highest count any provider reported at build "
                  "time; providers disagree and counts drift.",
                  "Terms come from titles and abstracts only."],
    }


def load_snapshot_papers(engine: Engine, snapshot_id: str) -> list[LandscapePaper]:
    with Session(engine) as session:
        rows = session.execute(
            select(PaperRecordRow, PaperMetadataRow, SnapshotPaperRow.forced)
            .join(SnapshotPaperRow, SnapshotPaperRow.paper_id == PaperRecordRow.paper_id)
            .outerjoin(PaperMetadataRow, PaperMetadataRow.paper_id == PaperRecordRow.paper_id)
            .where(SnapshotPaperRow.snapshot_id == snapshot_id)).all()
    out = []
    for paper, meta, forced in rows:
        date = paper.published_date or paper.first_version_date
        providers = frozenset(str(r.get("provider")) for r in (meta.raw if meta else [])
                              if isinstance(r, dict) and r.get("provider"))
        counts = [int(v) for v in (meta.citation_counts if meta else {}).values()
                  if isinstance(v, int | float)]
        oa = bool(paper.oa_pdf_url) or bool(meta and meta.oa_locations)
        abstract = meta.abstract if meta and meta.abstract else ""
        out.append(LandscapePaper(paper_id=paper.paper_id, year=date.year if date else None,
                                  providers=providers, open_access=oa,
                                  citation_count=max(counts) if counts else None,
                                  text=f"{paper.title}. {abstract}", forced=bool(forced),
                                  oa_pdf=bool(paper.oa_pdf_url)))
    return sorted(out, key=lambda p: p.paper_id)


def snapshot_landscape(engine: Engine, snapshot_id: str) -> dict[str, Any]:
    with Session(engine) as session:
        if session.get(SnapshotRow, snapshot_id) is None:
            raise KeyError(f"unknown snapshot {snapshot_id}")
    return describe_snapshot(load_snapshot_papers(engine, snapshot_id), snapshot_id=snapshot_id)
