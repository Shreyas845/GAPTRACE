"""Measurement for docs/INDEX_FINDING.md: approximate (HNSW) versus exact dense candidates.

No LLM call, no verdict, nothing stored. Uses the embedder and, for part 3, the reranker.
Dev gold is read here only to name each row's closing paper (an evaluation read).

    uv run --no-sync python scripts/index_finding.py --out runs/eval/index_finding.json

Part 2 (closure pools): for each pool, as-of date and frozen condition, the candidate chunks
are built exactly as `pool_passages` builds them (selected papers available at the date,
source versions excluded, chunker version, embedded chunks). The ANN path is the query the
code runs today; the exact path is the same query with index scans off, so Postgres filters
to the pool first and sorts by exact cosine distance.

Part 3 (E2 discovery): each dev row with a closing paper queries its domain snapshot with
its gap quote (the eval-retrieval protocol), once with the code's dense step and once with
an exact dense step; recall@20 is whether the closing paper ranks in the top 20 papers.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlalchemy import bindparam, select, text  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from adapters.scholarly.ids import normalize_title  # noqa: E402
from contracts.models import ClosureCondition, GapObject, PaperRecord  # noqa: E402
from core.config import PROFILES, get_settings  # noqa: E402
from core.db import make_engine, repository  # noqa: E402
from core.db.models import ChunkRow, GapPoolRow  # noqa: E402
from engines.e2_corpus import pool as pool_mod  # noqa: E402
from engines.e2_corpus.chunking import CHUNKER_VERSION  # noqa: E402

DEMO_RUNS = {"TH-I06": "R-01M98G98XYT6QQEY9574TJP0BN", "TH-I04": "R-01M982DMYHJ0Z2BCD9M84PNCWG",
             "TH-I01": "R-01M981FEAHSM6ZCTV5CSHZC3PW"}
DEMO_AS_OF = date(2026, 12, 1)
POOL_SQL = text("SELECT chunk_id FROM chunks WHERE chunk_id IN :ids "
                "ORDER BY embedding <=> CAST(:q AS vector) LIMIT :n"
                ).bindparams(bindparam("ids", expanding=True))


def vec_literal(vec: Iterable[float]) -> str:
    return "[" + ",".join(f"{x:.7f}" for x in vec) + "]"


def dense(engine: Any, sql: Any, params: dict[str, Any], *, exact: bool,
          iterative: bool = False) -> list[Any]:
    with engine.connect() as conn:
        if exact:
            conn.execute(text("SET LOCAL enable_indexscan = off"))
            conn.execute(text("SET LOCAL enable_bitmapscan = off"))
        elif iterative:
            conn.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
        return [tuple(r) for r in conn.execute(sql, params).all()]


def index_settings(engine: Any) -> dict[str, Any]:
    with engine.connect() as conn:
        conn.execute(text("SELECT embedding <=> embedding FROM chunks LIMIT 0"))  # load vector
        out = {"pgvector": conn.scalar(text(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'")),
            "index": conn.scalar(text("SELECT indexdef FROM pg_indexes WHERE tablename = "
                                      "'chunks' AND indexdef ILIKE '%hnsw%'")),
            "embedded_chunks": conn.scalar(text(
                "SELECT count(*) FROM chunks WHERE embedding IS NOT NULL"))}
        for name in ("hnsw.ef_search", "hnsw.iterative_scan", "hnsw.max_scan_tuples"):
            out[name] = conn.scalar(text(f"SHOW {name}"))
    return out


def pool_chunk_ids(engine: Any, pool_id: str, as_of: date, source: PaperRecord
                   ) -> tuple[list[str], dict[str, str]]:
    """The chunk IDs `pool_passages` ranks, and each document's pool paper ID."""
    papers = pool_mod.pool_papers_as_of(engine, pool_id, as_of)
    with Session(engine) as session:
        records = {r.paper_id: r for r in repository.load_in(
            session, PaperRecord, "paper_id", [p["paper_id"] for p in papers])}
    key = normalize_title(source.title)
    excluded = {pid for pid, r in records.items()
                if pid == source.paper_id or normalize_title(r.title) == key}
    usable = [p for p in papers if p["paper_id"] not in excluded and p["document_id"]]
    doc_paper = {p["document_id"]: p["paper_id"] for p in usable}
    with Session(engine) as session:
        ids = sorted(session.scalars(select(ChunkRow.chunk_id).where(
            ChunkRow.document_id.in_(list(doc_paper) or ["none"]),
            ChunkRow.chunker_version == CHUNKER_VERSION, ChunkRow.embedding.is_not(None))))
    return ids, doc_paper


def chunk_papers(engine: Any, chunk_ids: Iterable[str], doc_paper: dict[str, str]
                 ) -> dict[str, set[str]]:
    ids = list(chunk_ids)
    if not ids:
        return {}
    with Session(engine) as session:
        rows = session.execute(select(ChunkRow.chunk_id, ChunkRow.paper_id,
                                      ChunkRow.document_id).where(
            ChunkRow.chunk_id.in_(ids))).all()
    return {cid: {pid, doc_paper.get(did, pid)} for cid, pid, did in rows}


def pool_targets(engine: Any, gold_dir: Path) -> list[dict[str, Any]]:
    """(label, pool, as_of, closing paper IDs) for the stored eval-e5 runs and the demos."""
    from eval.gold_loaders import load_gap_rows
    from eval.pool_eval import _paper_ids

    out: list[dict[str, Any]] = []
    evals = sorted((ROOT / "runs" / "eval").glob("*/e5.json"), key=lambda p: p.stat().st_mtime)
    e5 = json.loads(evals[-1].read_text(encoding="utf-8"))
    rows = {r.row_id: r for r in load_gap_rows(gold_dir).valid}
    for run in e5["runs"]:
        row = rows.get(run["row_id"])
        closing = _paper_ids(engine, row.closing_paper) if row and row.closing_paper else []
        out.append({"label": f"{run['row_id']} {run['kind']}", "pool_id": run.get("detail_pool"),
                    "as_of": date.fromisoformat(run["as_of"]), "closing_ids": closing,
                    "closing": str(row.closing_paper) if row and row.closing_paper else None,
                    "source": "eval-e5 " + e5["run_id"]})
    for idea, run_id in DEMO_RUNS.items():
        summary = json.loads((ROOT / "runs" / run_id / "summary.json").read_text("utf-8"))
        gaps = [v["gap_id"] for v in summary.get("verdicts") or []]
        gaps += list((summary.get("incomplete_gaps") or {}).keys())
        with Session(engine) as session:
            pools = session.scalars(select(GapPoolRow).where(
                GapPoolRow.gap_id.in_(gaps), GapPoolRow.profile == "fast",
                GapPoolRow.as_of_max >= DEMO_AS_OF).order_by(GapPoolRow.gap_id,
                                                              GapPoolRow.created_at)).all()
            found = {p.gap_id for p in pools}
            for p in pools:
                out.append({"label": f"{idea} {p.gap_id}", "pool_id": p.pool_id,
                            "as_of": DEMO_AS_OF, "closing_ids": [], "closing": None,
                            "source": run_id})
        for g in gaps:
            if g not in found:
                out.append({"label": f"{idea} {g}", "pool_id": None, "as_of": DEMO_AS_OF,
                            "closing_ids": [], "closing": None, "source": run_id})
    return out


def measure_pools(engine: Any, embedder: Any, instruction: str, gold_dir: Path
                  ) -> list[dict[str, Any]]:
    results = []
    for t in pool_targets(engine, gold_dir):
        entry = {k: (v.isoformat() if isinstance(v, date) else v) for k, v in t.items()
                 if k != "closing_ids"}
        if not t["pool_id"]:
            results.append({**entry, "status": "no_pool"})
            continue
        with Session(engine) as session:
            row = session.get(GapPoolRow, t["pool_id"])
            gap = repository.load_in(session, GapObject, "gap_id", [row.gap_id])[0]
            source = repository.load_in(session, PaperRecord, "paper_id",
                                        gap.source_paper_ids[:1])[0]
            conds = repository.load_in(session, ClosureCondition, "condition_id",
                                       list(row.condition_ids))
        ids, doc_paper = pool_chunk_ids(engine, t["pool_id"], t["as_of"], source)
        closing = set(t["closing_ids"])
        in_pool = bool(closing & set(doc_paper.values()))
        per = []
        for c in sorted(conds, key=lambda c: c.condition_id):
            if not ids:
                per.append({"condition_id": c.condition_id, "ann": 0, "exact": 0, "overlap": 0,
                            "closing_ann": False, "closing_exact": False})
                continue
            q = vec_literal(embedder.embed([instruction + c.text])[0])
            params = {"q": q, "ids": ids, "n": pool_mod.DENSE_CANDIDATES}
            ann = [r[0] for r in dense(engine, POOL_SQL, params, exact=False)]
            exact = [r[0] for r in dense(engine, POOL_SQL, params, exact=True)]
            papers = chunk_papers(engine, set(ann) | set(exact), doc_paper)
            per.append({"condition_id": c.condition_id, "ann": len(ann), "exact": len(exact),
                        "overlap": len(set(ann) & set(exact)),
                        "closing_ann": any(papers[x] & closing for x in ann),
                        "closing_exact": any(papers[x] & closing for x in exact)})
        results.append({**entry, "status": "measured", "gap_id": row.gap_id,
                        "pool_chunks": len(ids), "closing_in_pool": in_pool if closing else None,
                        "conditions": per})
    return results


def measure_discovery(engine: Any, embedder: Any, reranker: Any, settings: Any
                      ) -> list[dict[str, Any]]:
    from engines.common import EngineContext
    from engines.e2_corpus.retrieval import SnapshotRetriever, latest_snapshot
    from eval.gold_loaders import load_gap_rows
    from eval.retrieval_eval import evaluate_rows

    rows = load_gap_rows(settings.gold_dev_dir).valid
    snapshots = {d: latest_snapshot(engine, d) for d in sorted({r.domain for r in rows})}
    stats: dict[str, dict[str, Any]] = {}
    current: dict[str, str] = {"row": ""}

    def make(mode: str) -> dict[str, Any]:
        out = {}
        for d, s in snapshots.items():
            if not s:
                continue
            r = SnapshotRetriever(engine, s, embedder, reranker,
                                  query_instruction=settings.embedder_query_instruction)
            orig = r._dense

            def patched(query_vec: list[float], allowed: set[str], limit: int, *,
                        _orig: Any = orig, _mode: str = mode) -> list[tuple[str, float]]:
                sql = text("SELECT chunk_id, 1 - (embedding <=> CAST(:q AS vector)) AS sim "
                           "FROM chunks WHERE embedding IS NOT NULL AND chunk_id IN :ids "
                           "ORDER BY embedding <=> CAST(:q AS vector) LIMIT :n"
                           ).bindparams(bindparam("ids", expanding=True))
                params = {"q": vec_literal(query_vec), "ids": sorted(allowed), "n": limit}
                exact = [(c, float(s)) for c, s in dense(engine, sql, params, exact=True)]
                ann = _orig(query_vec, allowed, limit)
                st = stats.setdefault(current["row"], {})
                st.update({"allowed": len(allowed), "limit": limit, "ann": len(ann),
                           "exact": len(exact),
                           "overlap": len({c for c, _ in ann} & {c for c, _ in exact})})
                return exact if _mode == "exact" else ann
            r._dense = patched  # type: ignore[method-assign]
            out[d] = r
        return out

    results: dict[str, dict[str, Any]] = {}
    for mode in ("ann", "exact"):
        retrievers = make(mode)
        for row in rows:
            current["row"] = row.row_id
            res = evaluate_rows([row], snapshots=snapshots, retrievers=retrievers,
                                engine=engine, make_ctx=lambda d, _row=row: EngineContext(
                                    run_id="R-index-finding", as_of=d, is_mock=False,
                                    profile=PROFILES["fast"],
                                    corpus_snapshot_id=snapshots.get(_row.domain)), k=20)[0]
            e = results.setdefault(row.row_id, {"row_id": row.row_id, "domain": row.domain,
                                                "closing": res.closing, "status": res.status})
            e[f"rank_{mode}"] = res.paper_rank
            e[f"dense_{mode}"] = dict(stats.get(row.row_id, {}))
    return list(results.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from orchestration.services import make_embedder, make_reranker

    settings = get_settings()
    engine = make_engine(settings.database_url)
    embedder = make_embedder(settings)
    data = {"settings": index_settings(engine),
            "pool_dense_candidates": pool_mod.DENSE_CANDIDATES,
            "passages_per_condition_fast": PROFILES["fast"].passages_per_condition,
            "retrieval_candidates_fast": PROFILES["fast"].retrieval_candidates}
    data["pools"] = measure_pools(engine, embedder, settings.embedder_query_instruction,
                                  settings.gold_dev_dir)
    data["discovery"] = measure_discovery(engine, embedder, make_reranker(settings), settings)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
