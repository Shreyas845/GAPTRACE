"""C2 eval-pool: is the gold closing paper in a gap's closure pool? (Gold is read only here.)

The pool builder never sees these fields (Addendum 4 D1). This module turns the dev rows
into (row_id, as_of) targets with as_of = closing date + 30 days (the Phase 4A protocol),
and after the pools are built it looks the closing paper up in each pool.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, or_, select
from sqlalchemy.orm import Session

from core.db.models import GapPoolPaperRow, GapPoolRow, PaperRecordRow
from eval.gold_loaders import PaperRef, load_gap_rows

AS_OF_MARGIN = timedelta(days=30)


@dataclass(frozen=True)
class PoolTarget:
    row_id: str
    as_of: date


@dataclass(frozen=True)
class PoolTargets:
    targets: list[PoolTarget]
    no_closing_paper: list[str]
    human_verified: int
    rows: int


def pool_targets(gold_dir: Path) -> PoolTargets:
    from eval.e4_eval import human_verified

    rows = load_gap_rows(gold_dir).valid
    targets = [PoolTarget(r.row_id, r.closing_paper_date + AS_OF_MARGIN) for r in rows
               if r.closing_paper is not None and r.closing_paper_date is not None]
    missing = [r.row_id for r in rows if r.closing_paper is None
               or r.closing_paper_date is None]
    return PoolTargets(targets, missing, sum(human_verified(r.search_notes) for r in rows),
                       len(rows))


def _paper_ids(engine: Engine, ref: PaperRef) -> list[str]:
    cond = (or_(PaperRecordRow.arxiv_id == ref.value,
                PaperRecordRow.doi == f"10.48550/arxiv.{ref.value.lower()}")
            if ref.kind == "arxiv" else PaperRecordRow.doi == ref.value)
    with Session(engine) as session:
        return list(session.scalars(select(PaperRecordRow.paper_id).where(cond)))


def score_pools(engine: Engine, gold_dir: Path, pools: dict[str, str]) -> list[dict[str, Any]]:
    """One row per dev row: where the closing paper is in its pool (row_id -> pool_id)."""
    out: list[dict[str, Any]] = []
    for row in load_gap_rows(gold_dir).valid:
        closing = row.closing_paper
        entry: dict[str, Any] = {"row_id": row.row_id,
                                 "closing": str(closing) if closing else "none",
                                 "closing_date": row.closing_paper_date,
                                 "pool_id": pools.get(row.row_id)}
        if closing is None or row.closing_paper_date is None:
            out.append({**entry, "status": "no_closing_paper"})
            continue
        pool_id = pools.get(row.row_id)
        if pool_id is None:
            out.append({**entry, "status": "no_pool"})
            continue
        ids = _paper_ids(engine, closing)
        with Session(engine) as session:
            pool = session.get(GapPoolRow, pool_id)
            hits = session.scalars(select(GapPoolPaperRow).where(
                GapPoolPaperRow.pool_id == pool_id,
                GapPoolPaperRow.paper_id.in_(ids))).all() if ids else []
        hit = hits[0] if hits else None
        out.append({**entry,
                    "status": "found" if hit else "not_found",
                    "as_of": pool.as_of_max if pool else None,
                    "in_candidates": hit is not None,
                    "in_window": bool(hit and hit.rank is not None),
                    "selected": bool(hit and hit.selected),
                    "rank": hit.rank if hit else None,
                    "available_date": hit.available_date if hit else None,
                    "sources": list(hit.sources) if hit else [],
                    "candidates_in_window": (pool.coverage or {}).get("in_window")
                    if pool else None})
    return out
