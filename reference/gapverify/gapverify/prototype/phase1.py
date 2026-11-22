"""Phase 1 prototype (thin E2 -> E4 -> E5-retrieval slice, no model training).

paper -> section-tagged sentences -> rule-based gap-claim candidates -> later citing papers (Semantic Scholar)
-> candidate evidence passages per gap (citation contexts first, then abstract sentences), all appended to the
SQLite evidence store with provenance, plus runs/<name>/phase1.json.

  python -m gapverify.prototype.phase1 --paper 2012.15832 --out runs/shortformer/
  python -m gapverify.prototype.phase1 --paper data/raw_pdfs/x.pdf --s2-id ARXIV:2012.15832 --date 2020-12-31 --out runs/x/

Phase 1 does NOT verify gaps. Every gap is reported as Undetermined: either no candidate evidence was found, or
candidate evidence exists but no verification step has run. Nothing here is ever reported as Open.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import time
import uuid
from pathlib import Path

from ..evidence import EvidenceStore
from ..ingestion import ingest_pdf
from ..retrieval import PooledIndex
from ..s2client import S2Client
from . import gapcues

RULE_BASED = "rule-based baseline"
ARXIV_NEW = re.compile(r"^(\d{4}\.\d{4,5})(v\d+)?$")
ARXIV_OLD = re.compile(r"^([a-z\-]+(\.[A-Z]{2})?/\d{7})(v\d+)?$")
REPO_ROOT = Path(__file__).resolve().parents[2]


def arxiv_id_of(s: str) -> str | None:
    """Version-less arXiv id if `s` is one (e.g. '2012.15832v2' -> '2012.15832'), else None."""
    s = s.strip().removeprefix("arXiv:").removeprefix("ARXIV:")
    m = ARXIV_NEW.match(s) or ARXIV_OLD.match(s)
    return m.group(1) if m else None


def find_gap_checkpoint(explicit: str | None = None) -> Path | None:
    """A trained gap-claim checkpoint (dir with meta.json written by gapclaim.train), or None."""
    cands = [Path(explicit)] if explicit else [REPO_ROOT / "runs" / "gapclaim", Path("runs") / "gapclaim"]
    for c in cands:
        if (c / "meta.json").exists() and (c / "config.json").exists():
            return c
    if explicit:
        raise FileNotFoundError(f"--gap-model {explicit} is not a trained checkpoint (needs meta.json + config.json)")
    return None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_paper(arg: str, raw_dir: Path, s2: S2Client, s2_id: str | None = None, date: str | None = None,
                  arxiv_session=None) -> dict:
    """Source paper record: {paper_id, arxiv_id, s2_id, title, date, date_source, pdf_path, source, retrieved_at}."""
    from .. import corpus

    aid = arxiv_id_of(arg)
    if aid and not Path(arg).exists():
        meta = corpus.fetch_by_id(aid, session=arxiv_session)
        fetched = time.time()
        if meta is None:
            raise ValueError(f"arXiv has no paper {aid}")
        rows = corpus.download([meta], raw_dir, session=arxiv_session)
        if not rows:
            raise RuntimeError(f"PDF download failed for arXiv {aid}")
        return {"paper_id": rows[0]["paper_id"], "arxiv_id": aid, "s2_id": s2_id or f"ARXIV:{aid}",
                "title": meta["title"], "date": date or meta["published"],
                "date_source": "cli" if date else "arxiv_v1_published",
                "primary_category": meta.get("primary_category", ""), "pdf_path": rows[0]["pdf_path"],
                "source": f"arxiv:{aid}", "retrieved_at": fetched}
    pdf = Path(arg)
    if not pdf.exists():
        raise FileNotFoundError(f"{arg} is neither an arXiv id nor an existing PDF")
    aid = arxiv_id_of(pdf.stem.replace("_", "/")) or arxiv_id_of(pdf.stem)
    s2_id = s2_id or (f"ARXIV:{aid}" if aid else None)
    if not s2_id:
        raise ValueError("local PDF without an arXiv-id filename: pass --s2-id (and ideally --date)")
    title, date_source = "", "cli"
    if not date:
        p = s2.get_paper(s2_id)
        if p.get("_not_found"):
            raise ValueError(f"Semantic Scholar does not know {s2_id}; pass --date")
        date, title, date_source = S2Client._date(p), p.get("title", ""), "semantic_scholar"
        if not date:
            raise ValueError(f"no publication date for {s2_id}; pass --date")
    return {"paper_id": pdf.stem, "arxiv_id": aid, "s2_id": s2_id, "title": title, "date": date,
            "date_source": date_source, "primary_category": "", "pdf_path": str(pdf),
            "source": f"local_pdf:{pdf}", "retrieved_at": pdf.stat().st_mtime}


def extract_gaps(records: list[dict], paper_id: str, classifier=None, extractor_name: str = RULE_BASED) -> list[dict]:
    """Gap-claim candidates in document order. Rule-based (labeling.GAP_PATTERNS) unless a trained classifier
    is given. Each gap is a HYPOTHESIS until verified."""
    if classifier is not None:
        hits = [(r, r.get("gap_score")) for r in classifier.extract(records)]
    else:
        hits = [(r, None) for r in records if gapcues.match(r["sentence"], r["section"])]
    gaps = []
    for r, score in sorted(hits, key=lambda h: h[0]["position"]):
        m = gapcues.match(r["sentence"], r["section"]) or {}
        gaps.append({"gap_id": f"{paper_id}:gap:{r['position']}", "sentence": r["sentence"], "section": r["section"],
                     "position": r["position"], "sentence_id": r["sentence_id"],
                     "gap_type": m.get("gap_type", "unclassified"),
                     "gap_type_guess": m.get("gap_type_guess", "unknown"), "matched_cue": m.get("cue"),
                     "cue_name": m.get("cue_name"), "key_phrase": m.get("key_phrase"),
                     "query_text": m.get("query_text", r["sentence"]), "gap_score": score,
                     "source_paper_id": paper_id, "extractor": extractor_name, "statement_type": "HYPOTHESIS"})
    return gaps


def eyeball_sample(gaps: list[dict], n: int = 5) -> list[dict]:
    """n gaps evenly spaced through the paper (deterministic), so the sample is not just the introduction."""
    if len(gaps) <= n:
        return list(gaps)
    return [gaps[round(i * (len(gaps) - 1) / (n - 1))] for i in range(n)]


def run(paper: str, out_dir: str | Path, db: str | Path = "data/evidence.sqlite", raw_dir: str | Path = "data/raw_pdfs",
        s2_id: str | None = None, date: str | None = None, gap_model: str | None = None, k: int = 5,
        min_shared_terms: int = 2, max_citers: int = 1000, s2_retries: int = 6, s2: S2Client | None = None, arxiv_session=None,
        store: EvidenceStore | None = None, today: str | None = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    store = store or EvidenceStore(db)
    s2 = s2 or S2Client(store, max_retries=s2_retries)
    today = today or dt.date.today().isoformat()
    run_id = f"{out_dir.name}-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
    params = {"paper": paper, "s2_id": s2_id, "date": date, "gap_model": gap_model, "k": k,
              "min_shared_terms": min_shared_terms, "max_citers": max_citers, "today": today}
    store.start_run(run_id, "gapverify.prototype.phase1", params)
    failures: list[dict] = []
    result = {"run_id": run_id, "created_at": dt.datetime.now().isoformat(timespec="seconds"), "params": params,
              "paper": None, "extractor": None, "gaps": [], "own_limitations_or_future_work": [], "citers": {},
              "evidence": [], "counts": {},
              "failures": failures,
              "notes": ["Phase 1 performs no verification: every gap is Undetermined.",
                        "'has candidate evidence' means a passage shares >= 2 non-generic content words with the "
                        "gap, or 1 rare word from its key phrase; it does not mean the passage addresses the gap.",
                        "own_limitations_or_future_work are the paper's own statements, not claims about prior "
                        "work; they are not counted as gaps.",
                        "No accuracy has been measured for the extractor or the retriever."]}

    def finish() -> dict:
        txt = json.dumps(result, indent=2, ensure_ascii=False)
        (out_dir / "phase1.json").write_text(txt, encoding="utf-8")          # latest
        (out_dir / f"phase1.{run_id}.json").write_text(txt, encoding="utf-8")  # every run kept
        return result

    # 1. ingest
    try:
        src = resolve_paper(paper, Path(raw_dir), s2, s2_id, date, arxiv_session)
        records = ingest_pdf(src["pdf_path"], src["paper_id"])
        src["n_sentences"] = len(records)
        src["sections"] = sorted({r["section"] for r in records})
        src["pdf_sha256"] = _sha256(Path(src["pdf_path"]))
    except Exception as e:
        failures.append({"step": "ingest", "error": f"{type(e).__name__}: {e}"})
        return finish()
    if not records:
        failures.append({"step": "ingest", "error": "no sentences extracted from the PDF"})
    result["paper"] = src
    store.append_paper(src["paper_id"], "source", src, run_id=run_id, source=src["source"],
                       retrieved_at=src["retrieved_at"], step="phase1.ingest")

    # 2. gap-claim candidates
    ckpt = find_gap_checkpoint(gap_model)
    if ckpt is not None:
        from ..gapclaim import GapClaimClassifier

        name = f"trained checkpoint {ckpt}"
        gaps = extract_gaps(records, src["paper_id"], GapClaimClassifier(str(ckpt)), name)
        result["extractor"] = {"name": name, "checkpoint": str(ckpt)}
    else:
        gaps = extract_gaps(records, src["paper_id"])
        result["extractor"] = {"name": RULE_BASED, "checkpoint": None,
                               "detail": "typed regex cues in prototype/gapcues.py (absence, "
                                         "existing_method_limitation, own_limitation_or_future_work); no trained "
                                         "gap-claim checkpoint found in the repo"}
    for g in gaps:
        g["store_row_id"] = store.append_gap(g, run_id=run_id, source=f"{src['source']}#sentence:{g['position']}",
                                             retrieved_at=src["retrieved_at"], step="phase1.extract:gapcues_v1"
                                             if ckpt is None else "phase1.extract:gapclaim_checkpoint")

    # 3. later citing papers
    citers: list[dict] = []
    s2_paper: dict = {}
    try:
        s2_paper = s2.get_paper(src["s2_id"])
        if s2_paper.get("_not_found"):
            raise LookupError(f"Semantic Scholar does not know {src['s2_id']}")
        citers = s2.citing_after(src["s2_id"], src["date"], max_items=max_citers, today=today)
    except Exception as e:
        failures.append({"step": "fetch_citers", "error": f"{type(e).__name__}: {e}"})
    cit_source = f"semantic_scholar:/paper/{src['s2_id']}/citations"
    for c in citers:
        store.append_paper(c["citing_id"], "citer", {**c, "cites": src["paper_id"]}, run_id=run_id,
                           source=cit_source, retrieved_at=c.get("retrieved_at"), step="phase1.fetch_citers",
                           commit=False)
    store.commit()
    result["citers"] = {**s2.last_stats, "s2_reported_citation_count": s2_paper.get("citationCount"),
                        "s2_paper_id": s2_paper.get("paperId"), "source_date_used": src["date"]}
    if not s2.last_stats:
        result["citers"]["kept"] = 0

    # 4 + 5. candidate evidence per gap, appended to the store
    index = PooledIndex(citers, min_shared_terms=min_shared_terms, stopwords=gapcues.GENERIC_RESEARCH_WORDS)
    step = "phase1.retrieve:pooled_bm25_tfidf_v2"
    for g in gaps:
        ids = []
        for p in index.query(g["query_text"], k, key_text=g["key_phrase"]):
            c = p["citing"]
            extra = {"bm25": p["bm25"], "dense": p["dense"], "shared_terms": p["shared_terms"],
                     "matched_terms": p["matched_terms"], "match_rule": p["match_rule"],
                     "abstract_only": p["abstract_only"], "date_suspect": c["date_suspect"],
                     "citer_n_contexts": len(c["contexts"]), "influential": c["influential"], "gap_id": g["gap_id"]}
            eid = store.add_evidence(g["gap_id"], c["citing_id"], p["text"], p["source"], p["score"], c["url"],
                                     c["title"], c["date"],
                                     provenance={"run_id": run_id, "source": f"{cit_source}#{p['source']}",
                                                 "retrieved_at": c.get("retrieved_at"), "step": step,
                                                 "payload": extra})
            ids.append(eid)
            result["evidence"].append({"evidence_id": eid, "gap_id": g["gap_id"], "citing_paper_id": c["citing_id"],
                                       "title": c["title"], "date": c["date"], "url": c["url"],
                                       "passage": p["text"], "passage_source": p["source"],
                                       "retrieval_score": p["score"], "retrieved_at": c.get("retrieved_at"),
                                       "step": step, **extra})
        g["evidence_ids"] = ids
        g["n_evidence"] = len(ids)
        g["abstract_only_evidence"] = bool(ids) and all(
            e["abstract_only"] for e in result["evidence"] if e["gap_id"] == g["gap_id"])
        g["status"] = "Undetermined"
        g["status_reason"] = ("no candidate evidence retrieved" if not ids else
                              "candidate evidence retrieved but not verified (Phase 1 has no verification step)")
    # own limitations / future work are not claims about prior work: kept apart and never counted as gaps
    own = [g for g in gaps if g["gap_type"] == gapcues.OWN]
    gaps = [g for g in gaps if g["gap_type"] != gapcues.OWN]
    result["gaps"] = gaps
    result["own_limitations_or_future_work"] = own
    with_ev = [g for g in gaps if g["n_evidence"]]
    result["counts"] = {"sentences": len(records), "gaps": len(gaps),
                        "gaps_absence": sum(g["gap_type"] == gapcues.ABSENCE for g in gaps),
                        "gaps_existing_method_limitation": sum(g["gap_type"] == gapcues.EXISTING for g in gaps),
                        "own_limitation_or_future_work_items": len(own),
                        "own_items_with_candidate_evidence": sum(bool(g["n_evidence"]) for g in own),
                        "citers_fetched": result["citers"].get("fetched", 0),
                        "citers_kept_after_source": result["citers"].get("kept", 0),
                        "citers_with_contexts": result["citers"].get("with_contexts", 0),
                        "gaps_with_candidate_evidence": len(with_ev),
                        "gaps_with_context_evidence": sum(not g["abstract_only_evidence"] for g in with_ev),
                        "gaps_with_abstract_only_evidence": sum(g["abstract_only_evidence"] for g in with_ev),
                        "evidence_items": len(result["evidence"])}
    return finish()


def print_summary(res: dict, n_eyeball: int = 8) -> None:
    p = res.get("paper") or {}
    print(f"run {res['run_id']}")
    print(f"paper: {p.get('paper_id')}  {p.get('title', '')[:90]}  (date {p.get('date')})")
    if res.get("extractor"):
        print(f"extractor: {res['extractor']['name']}")
    for k_, v in res.get("counts", {}).items():
        print(f"  {k_}: {v}")
    if res.get("citers"):
        c = res["citers"]
        print(f"  S2 reported citationCount: {c.get('s2_reported_citation_count')}; excluded not-after: "
              f"{c.get('excluded_not_after', 0)}, ambiguous-year: {c.get('excluded_ambiguous_year', 0)}, "
              f"no-date: {c.get('excluded_no_date', 0)}; date_suspect kept: {c.get('date_suspect', 0)}")
    for title, items in (("gap sentences (prior-work claims)", res.get("gaps", [])),
                         ("own limitation / future work (NOT gaps)", res.get("own_limitations_or_future_work", []))):
        print(f"up to {n_eyeball} {title}, evenly spaced through the paper:")
        for g in eyeball_sample(items, n_eyeball):
            print(f"  {g['gap_id']} [{g['section']}] {g['gap_type']} cue={g['matched_cue']!r} ev={g['n_evidence']}")
            print(f"    {g['sentence']}")
    for f in res.get("failures", []):
        print(f"FAILURE at {f['step']}: {f['error']}")


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description="GapTrace Phase 1 prototype (no trained models)")
    ap.add_argument("--paper", required=True, help="arXiv id (e.g. 2012.15832) or path to a PDF")
    ap.add_argument("--out", required=True, help="output dir, e.g. runs/<name>/")
    ap.add_argument("--db", default="data/evidence.sqlite")
    ap.add_argument("--raw-dir", default="data/raw_pdfs")
    ap.add_argument("--s2-id", default=None, help="Semantic Scholar id, e.g. ARXIV:2012.15832 (local PDFs)")
    ap.add_argument("--date", default=None, help="source publication date YYYY-MM-DD (default: arXiv v1 date)")
    ap.add_argument("--gap-model", default=None, help="trained gap-claim checkpoint dir (default: runs/gapclaim if present)")
    ap.add_argument("--k", type=int, default=5, help="evidence passages per gap")
    ap.add_argument("--min-shared-terms", type=int, default=2)
    ap.add_argument("--max-citers", type=int, default=1000)
    ap.add_argument("--s2-retries", type=int, default=6, help="retries per request on 429/5xx (backoff up to 60 s)")
    a = ap.parse_args(argv)
    res = run(a.paper, a.out, a.db, a.raw_dir, a.s2_id, a.date, a.gap_model, a.k, a.min_shared_terms, a.max_citers,
              a.s2_retries)
    print_summary(res)
    print(f"-> {Path(a.out) / 'phase1.json'}")
    return 1 if res["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
