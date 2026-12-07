"""Compare eval-e5 before and after D-188 (exact closure-pool search), from stored details.

Both sides are scored by the same eval code (`eval.e5_eval`) from the stored verdict details:
"before" is the detail eval-e5 run BEFORE_RUN reused or wrote (the latest complete detail with
no `pool_search`, i.e. "ann", stored before that run's e5.json); "after" is the detail written
by the exact-mode run AFTER_RUN. AFTER_RUN may list several run IDs separated by commas: the
eval-e5 run, then any single-target run that resumed a target the eval run left incomplete
(the latest complete detail among them is used). Runs with no complete detail on either side
are excluded and listed. No LLM call and no network; dev gold is read only through
`eval.e5_eval` (never data/gold/test). Writes `runs/eval/e5_before_after.json`.

    uv run python scripts/e5_before_after.py BEFORE_RUN AFTER_RUN

(2026-12-07: BEFORE_RUN R-01M8HQ0P08D1CX76DH2NS7YMDF, AFTER_RUN R-01M98MPQEG8ZDKGRY9P2H098D7
plus the verify-gap run that resumed TH-G06 "before" after a provider error.)
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import date, datetime
from typing import Any

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from core.config import get_settings
from core.db.models import ChunkRow, VerdictDetailRow
from engines.e2_corpus.paper_text import DbPaperText
from eval.e5_eval import (
    RunRecord,
    closing_paper_ids,
    e5_extra_metrics,
    e5_targets,
    false_partial_runs,
    metrics,
    score_run,
    undetermined_reasons,
)


def pick(engine: Any, row_id: str, as_of: date, *, run_ids: set[str],
         until: datetime | None) -> dict[str, Any] | None:
    with Session(engine) as session:
        rows = session.scalars(select(VerdictDetailRow).where(
            VerdictDetailRow.as_of == as_of,
            VerdictDetailRow.details["row_id"].astext == row_id).order_by(
            VerdictDetailRow.created_at)).all()
    found = None
    for r in rows:
        d = dict(r.details)
        if d.get("incomplete"):
            continue
        if r.run_id in run_ids:
            found = d
        if until is not None and d.get("pool_search", "ann") == "ann" and r.created_at <= until:
            found = d
    return found


def record(target: Any, d: dict[str, Any], ids: set[str], text_of: Any) -> RunRecord:
    rec = RunRecord(target)
    rec.details = d
    rec.status = d.get("status")
    rec.incomplete = d.get("incomplete")
    rec.invalid_at_source = bool(d.get("invalid_at_source"))
    rec.condition_states = [c["state"] for c in d.get("conditions", [])]
    rec.reason_codes = list(d.get("gap_reason_codes", []))
    score_run(rec, ids, text_of)
    return rec


def summary(runs: list[RunRecord]) -> dict[str, Any]:
    head = [r for r in runs if r.group == "headline"]
    m = metrics(head, lambda r: r.status)
    extra = e5_extra_metrics(head)
    return {"headline runs": m["runs"], "coverage": m["coverage"],
            "accuracy on decided": m["accuracy_on_decided"],
            "false closure": m["false_closure_rate"], "false PARTIAL": m["false_partial"],
            "false PARTIAL runs": false_partial_runs(head, lambda r: r.status),
            "B3 closing-paper recall@20": extra["closing_paper_recall@20"],
            "quote verification": extra["quote_verification"],
            "undetermined": undetermined_reasons(head)}


def main(before_id: str, after_id: str) -> None:
    settings = get_settings()
    root = settings.runs_dir / "eval"
    before_path = root / before_id / "e5.json"
    before_json = json.loads(before_path.read_text(encoding="utf-8"))
    until = datetime.fromtimestamp(before_path.stat().st_mtime).astimezone()
    engine = create_engine(settings.database_url)
    texts = DbPaperText(engine)

    def text_of(chunk_id: str, paper_id: str) -> str | None:
        with Session(engine) as session:
            doc = session.scalar(select(ChunkRow.document_id).where(
                ChunkRow.chunk_id == chunk_id))
        return texts.canonical_text(doc) if doc else None

    targets, _ = e5_targets(settings.gold_dev_dir, date.today())
    before_as_of = {(r["row_id"], r["kind"]): date.fromisoformat(str(r["as_of"]))
                    for r in before_json["runs"]}
    pairs, excluded = [], []
    for t in targets:
        ids = closing_paper_ids(engine, t.closing) if t.closing else set()
        tb = replace(t, as_of=before_as_of.get((t.row_id, t.kind), t.as_of))
        db = pick(engine, t.row_id, tb.as_of, run_ids=set(), until=until)
        da = pick(engine, t.row_id, t.as_of, run_ids=set(after_id.split(",")), until=None)
        if db is None or da is None:
            excluded.append(f"{t.row_id} {t.kind} ({'no before' if db is None else ''}"
                            f"{'no complete after' if da is None else ''})")
            continue
        pairs.append((record(tb, db, ids, text_of), record(t, da, ids, text_of)))
    rows = [{"row": b.target.row_id, "run": b.target.kind, "as_of_before": b.target.as_of,
             "as_of_after": a.target.as_of, "gold": b.target.gold, "group": a.group,
             "before": b.status, "after": a.status,
             "conditions_before": b.condition_states, "conditions_after": a.condition_states,
             "recall20_before": b.recall20, "recall20_after": a.recall20,
             "quotes_before": b.quotes, "quotes_after": a.quotes,
             "pool_before": b.details.get("pool_id"), "pool_after": a.details.get("pool_id"),
             "pool_search_after": a.details.get("pool_search")}
            for b, a in pairs]
    out = {"before_run": before_id, "after_run": after_id, "excluded": excluded, "rows": rows,
           "before": summary([b for b, _ in pairs]), "after": summary([a for _, a in pairs]),
           "stored_before_headline": before_json["headline"]["E5"],
           "stored_before_extra": before_json["extra"]}
    (root / "e5_before_after.json").write_text(json.dumps(out, indent=2, default=str),
                                               encoding="utf-8")
    for r in rows:
        print(f"{r['row']:7} {r['run']:6} {r['as_of_after']} gold {r['gold']:19} "
              f"{str(r['before']):19} -> {str(r['after']):19} "
              f"{r['conditions_before']} -> {r['conditions_after']} "
              f"r@20 {r['recall20_before']}->{r['recall20_after']} "
              f"q {r['quotes_before']}->{r['quotes_after']} [{r['group']}]")
    print("excluded:", excluded)
    for k in out["before"]:
        if k != "undetermined":
            print(f"{k:28} {out['before'][k]!s:30} -> {out['after'][k]}")
    for side in ("before", "after"):
        print("UNDETERMINED reasons", side)
        for code, n, where in out[side]["undetermined"]:
            print(f"  {code:40} {n:3}  {', '.join(where)}")
    print("stored before headline:", out["stored_before_headline"], out["stored_before_extra"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
