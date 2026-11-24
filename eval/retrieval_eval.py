"""Closing-paper retrieval on dev gold rows (Phase 2 I).

For each valid dev gap row with a closing paper, query the domain snapshot with the gap
quote, filtered to papers available on or before the closing paper's date, excluding the
gap's own source paper, and report the closing paper's rank among distinct papers.
The gap quote is only a proxy for the condition queries E5 will issue in Phase 4.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

from sqlalchemy import Engine, or_, select
from sqlalchemy.orm import Session

from core.db.models import PaperRecordRow, SnapshotPaperRow
from engines.common import EngineContext
from engines.e2_corpus.retrieval import Retriever, SearchFilters, search_papers_in_order
from eval.gold_loaders import GapRow, PaperRef

PROXY_NOTE = ("Note: the gap quote is a proxy for the future condition queries; Phase 4 "
              "retrieves per frozen closure condition.")


@dataclass(frozen=True)
class RowResult:
    row_id: str
    domain: str
    closing: str
    as_of: date | None
    status: str
    paper_rank: int | None
    detail: str = ""


def resolve_paper(engine: Engine, snapshot_id: str,
                  ref: PaperRef) -> tuple[str, date | None] | None:
    """(paper_id, available date) of the snapshot member matching a gold reference."""
    with Session(engine) as session:
        members = select(SnapshotPaperRow.paper_id).where(
            SnapshotPaperRow.snapshot_id == snapshot_id)
        if ref.kind == "arxiv":
            cond = or_(PaperRecordRow.arxiv_id == ref.value,
                       PaperRecordRow.doi == f"10.48550/arxiv.{ref.value.lower()}")
        else:
            cond = PaperRecordRow.doi == ref.value
        row = session.execute(select(PaperRecordRow.paper_id, PaperRecordRow.first_version_date,
                                     PaperRecordRow.published_date)
                              .where(cond, PaperRecordRow.paper_id.in_(members))).first()
    if row is None:
        return None
    return row[0], row[1] or row[2]


def evaluate_rows(rows: Sequence[GapRow], *, snapshots: dict[str, str | None],
                  retrievers: dict[str, Retriever], engine: Engine,
                  make_ctx: Callable[[date], EngineContext], k: int = 20,
                  depth: int = 100) -> list[RowResult]:
    results = []
    for row in rows:
        if row.closing_paper is None or row.closing_paper_date is None:
            results.append(RowResult(row.row_id, row.domain, "NONE_FOUND", None,
                                     "no_closing_paper", None))
            continue
        snapshot = snapshots.get(row.domain)
        closing = str(row.closing_paper)
        if snapshot is None:
            results.append(RowResult(row.row_id, row.domain, closing, row.closing_paper_date,
                                     "no_snapshot", None))
            continue
        target = resolve_paper(engine, snapshot, row.closing_paper)
        if target is None:
            results.append(RowResult(row.row_id, row.domain, closing, row.closing_paper_date,
                                     "closing_paper_not_in_snapshot", None))
            continue
        target_id, available = target
        if available is not None and available > row.closing_paper_date:
            results.append(RowResult(row.row_id, row.domain, closing, row.closing_paper_date,
                                     "closing_paper_after_as_of", None,
                                     f"snapshot date {available}"))
            continue
        source = resolve_paper(engine, snapshot, row.source_paper)
        filters = SearchFilters(as_of=row.closing_paper_date,
                                exclude_paper_ids=frozenset({source[0]} if source else set()))
        ctx = make_ctx(row.closing_paper_date)
        found = retrievers[row.domain].search(ctx, row.gap_quote, filters, top_k=depth)
        ranked = search_papers_in_order(found.hits)
        rank = ranked.index(target_id) + 1 if target_id in ranked else None
        results.append(RowResult(row.row_id, row.domain, closing, row.closing_paper_date,
                                 "ranked" if rank else "not_retrieved", rank,
                                 f"{len(ranked)} papers returned"))
    return results


EVALUABLE = {"ranked", "not_retrieved", "closing_paper_not_in_snapshot",
             "closing_paper_after_as_of"}


def recall_summary(results: Sequence[RowResult], k: int = 20) -> tuple[int, float]:
    """(rows with a closing paper and a snapshot, recall@k). A closing paper missing from the
    snapshot counts as a miss: the corpus failed to make it retrievable."""
    evaluable = [r for r in results if r.status in EVALUABLE]
    if not evaluable:
        return 0, 0.0
    hits = sum(1 for r in evaluable if r.paper_rank is not None and r.paper_rank <= k)
    return len(evaluable), hits / len(evaluable)
