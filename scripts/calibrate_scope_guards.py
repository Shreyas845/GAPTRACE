"""Calibration data for the two scope guards (read-only over past runs; writes one new file).

1. Closest-paper similarity per claim, as E6 measures it: the cross-encoder's best score of the
   claim against any chunk of a paper, taken for the claim's top closest-work paper. Computed
   for every claim of the latest real (non-mock) run of each idea that has E6 output.
2. The same measure for out-of-domain probes: an idea text from another field against the
   snapshot's own top retrieved papers (best paper wins), on each snapshot used above.
3. Relevance of each stored E7 FACT source quote's passage (its chunk) against the claims
   (best claim), for the same runs.

Usage:
    uv run python scripts/calibrate_scope_guards.py "probe idea text" [more probe texts]

Writes runs/eval_scope/calibration.json. Gold data is never read.
"""

from __future__ import annotations

import json
import statistics
import sys
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from contracts import Chunk
from core.config.profiles import PROFILES
from core.config.settings import get_settings
from core.db import repository
from core.db.session import make_engine
from engines.common import EngineContext
from engines.e2_corpus.retrieval import SearchFilters, SnapshotRetriever
from orchestration.services import make_embedder, make_reranker

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / "eval_scope" / "calibration.json"


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def latest_runs() -> list[Path]:
    """Latest finished real run with E6 claims per idea text (run IDs sort by time)."""
    best: dict[str, Path] = {}
    for run in sorted(p for p in RUNS.glob("R-*") if p.is_dir()):
        summ, claims = run / "summary.json", run / "contracts" / "ClaimAssessment.json"
        if not (summ.exists() and claims.exists() and (run / "details.json").exists()):
            continue
        s = _load(summ)
        if s.get("is_mock") or not s.get("corpus_snapshot_id") or not _load(claims):
            continue
        idea = _load(run / "contracts" / "IdeaProfile.json")
        idea = idea[0] if isinstance(idea, list) else idea
        best[" ".join(idea["text"].split())] = run
    return sorted(best.values())


def stats(xs: list[float]) -> dict[str, Any]:
    if not xs:
        return {"n": 0}
    ys = sorted(xs)
    return {"n": len(ys), "min": round(ys[0], 3), "p10": round(ys[len(ys) // 10], 3),
            "median": round(statistics.median(ys), 3), "max": round(ys[-1], 3)}


def main(probes: list[str]) -> None:
    settings = get_settings()
    engine = make_engine(settings.database_url)
    embedder, reranker = make_embedder(settings), make_reranker(settings)
    retrievers: dict[str, SnapshotRetriever] = {}

    def retriever(sid: str) -> SnapshotRetriever:
        if sid not in retrievers:
            retrievers[sid] = SnapshotRetriever(
                engine, sid, embedder, reranker,
                query_instruction=settings.embedder_query_instruction)
        return retrievers[sid]

    def closeness(sid: str, text: str, pid: str) -> float | None:
        chunks = retriever(sid).paper_chunks(pid)
        return max(reranker.score(text, [c.text for c in chunks])) if chunks else None

    claims_out, facts_out = [], []
    for run in latest_runs():
        s = _load(run / "summary.json")
        sid = s["corpus_snapshot_id"]
        idea = _load(run / "contracts" / "IdeaProfile.json")
        idea = idea[0] if isinstance(idea, list) else idea
        text_of = {c["claim_id"]: c["text"] for c in idea["claims"]}
        for ca in _load(run / "contracts" / "ClaimAssessment.json"):
            top = (ca.get("closest_work_ids") or [None])[0]
            score = closeness(sid, text_of[ca["claim_id"]], top) if top else None
            claims_out.append({"run_id": run.name, "idea_id": s.get("idea_id"),
                               "snapshot_id": sid, "claim_id": ca["claim_id"],
                               "anticipation": ca["anticipation"], "top_paper": top,
                               "closest_score": score})
        e7 = [d for d in _load(run / "details.json") if d.get("engine") == "e7_feasibility"]
        evidence = {e["evidence_id"]: e for e in _load(run / "contracts" /
                                                         "EvidenceRecord.json")}
        if not e7:
            continue
        cited = {i["source"] for i in e7[0]["items"] if i["label"] == "FACT" and i.get("source")}
        for alias, src in e7[0]["sources"].items():
            ev = evidence.get(src["evidence_id"])
            if ev is None:
                continue
            with Session(engine) as session:
                chunk = repository.load_in(session, Chunk, "chunk_id", [ev["chunk_id"]])
            passage = chunk[0].text if chunk else src["quote"]
            best = max(reranker.score(t, [passage])[0] for t in text_of.values())
            facts_out.append({"run_id": run.name, "idea_id": s.get("idea_id"), "source": alias,
                              "cited_by_fact": alias in cited, "relevance": best,
                              "quote": src["quote"][:160]})

    probes_out = []
    for sid in sorted({c["snapshot_id"] for c in claims_out}):
        r = retriever(sid)
        for probe in probes:
            ctx = EngineContext(run_id="R-calibration", as_of=date(2026, 12, 1), is_mock=False,
                                profile=PROFILES["fast"], corpus_snapshot_id=sid)
            hits = r.search(ctx, probe, SearchFilters(), top_k=20)
            papers = list(dict.fromkeys(h.paper_id for h in hits.hits))[:10]
            scores = [x for p in papers if (x := closeness(sid, probe, p)) is not None]
            probes_out.append({"snapshot_id": sid, "probe": probe, "papers_scored": len(scores),
                               "closest_score": max(scores) if scores else None})

    in_domain = [c["closest_score"] for c in claims_out if c["closest_score"] is not None]
    cited = [f["relevance"] for f in facts_out if f["cited_by_fact"]]
    result = {
        "reranker": settings.reranker_model,
        "claims": claims_out, "facts": facts_out, "probes": probes_out,
        "summary": {"in_domain_closest_score": stats(in_domain),
                    "out_of_domain_probe_closest_score": stats(
                        [p["closest_score"] for p in probes_out if p["closest_score"] is not None]),
                    "fact_source_relevance_cited": stats(cited),
                    "fact_source_relevance_all": stats([f["relevance"] for f in facts_out])}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    for p in probes_out:
        print(p["snapshot_id"], round(p["closest_score"] or 0, 3), p["probe"][:60])
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
