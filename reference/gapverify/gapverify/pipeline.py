"""End-to-end: PDF -> annotated gap-claims with status + cited evidence.

python -m gapverify.pipeline --pdf data/raw_pdfs/x.pdf --s2-id ARXIV:2101.00001 --date 2021-01-01 \
    --gap-model runs/gapclaim --rel-model runs/relation --out data/processed/x_report.json [--tau 0.6]
(--date is the SOURCE paper's publication date; only later citing papers are used.)
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from .evidence import EvidenceStore
from .ingestion import ingest_pdf
from .relations import build_triples
from .retrieval import HybridRetriever, retrieve_for_claim
from .verdict import aggregate


def process_paper(paper_id: str, s2_id: str, source_date: str, sentences: list[dict], extractor, s2, retriever,
                  relation_clf, store: EvidenceStore, tau: float = 0.6, max_claims: int = 30,
                  max_citing: int = 40) -> list[dict]:
    """extractor.extract(records)->records with gap_score; relation_clf.predict(rows)->[{relation,conf,probs}]."""
    claims = sorted(extractor.extract(sentences), key=lambda r: -r["gap_score"])[:max_claims]
    citing = s2.citing_after(s2_id, source_date) if claims else []
    out = []
    for c in claims:
        claim_id = f"{paper_id}:{c['sentence_id']}"
        items = retrieve_for_claim(claim_id, c["sentence"], citing, retriever, store, max_papers=max_citing)
        triples = build_triples(claim_id, paper_id, c["sentence"], source_date, items)
        preds = relation_clf.predict(triples) if triples else []
        scored = []
        for t, p in zip(triples, preds):
            if t.get("evidence_id") not in ("", None):
                store.set_relation(int(t["evidence_id"]), p["relation"], p["conf"], p["probs"])
            scored.append({"evidence_id": t.get("evidence_id"), "citing_paper_id": t["citing_paper_id"],
                           "relation": p["relation"], "conf": p["conf"], "context": t["context"],
                           "citing_claim": t["citing_claim"], "abstract_only": t.get("abstract_only", 0)})
        verdict = aggregate(scored, tau)
        ev_rows = {r["evidence_id"]: r for r in store.get_evidence(claim_id)}
        evidence = [{**ev_rows[i], "relation": next((s["relation"] for s in scored if s["evidence_id"] == i), None)}
                    for i in verdict["evidence_ids"] if i in ev_rows]
        out.append({"paper_id": paper_id, "claim_id": claim_id, "claim_text": c["sentence"], "section": c["section"],
                    "gap_score": c["gap_score"], "status": verdict["status"], "reason": verdict["reason"],
                    "evidence_ids": verdict["evidence_ids"], "evidence": evidence,
                    "n_citing_considered": len({s["citing_paper_id"] for s in scored}),
                    "abstract_only_evidence": bool(scored) and all(s["abstract_only"] for s in scored)})
    return out


def to_html(claims: list[dict], title: str) -> str:
    rows = []
    for c in claims:
        ev = "".join(f"<li><a href='{html.escape(e.get('url') or '#')}'>{html.escape(e.get('title') or e['citing_paper_id'])}</a>"
                     f" ({html.escape(str(e.get('relation')))}): {html.escape(e['passage'])}</li>" for e in c["evidence"])
        warn = " <em>(abstract-only evidence)</em>" if c.get("abstract_only_evidence") else ""
        rows.append(f"<h3>{html.escape(c['status'])}{warn}</h3><blockquote>{html.escape(c['claim_text'])}</blockquote>"
                    f"<p>{html.escape(c['reason'])}</p><ul>{ev}</ul>")
    return f"<html><body><h1>{html.escape(title)}</h1>{''.join(rows)}</body></html>"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True); ap.add_argument("--s2-id", required=True); ap.add_argument("--date", required=True)
    ap.add_argument("--gap-model", required=True); ap.add_argument("--rel-model", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--db", default="data/evidence.sqlite")
    a = ap.parse_args(argv)
    from .gapclaim import GapClaimClassifier
    from .relations import RelationClassifier
    from .s2client import S2Client

    store = EvidenceStore(a.db)
    paper_id = Path(a.pdf).stem
    claims = process_paper(paper_id, a.s2_id, a.date, ingest_pdf(a.pdf, paper_id), GapClaimClassifier(a.gap_model),
                           S2Client(store), HybridRetriever(), RelationClassifier(a.rel_model), store, a.tau)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(claims, indent=2))
    Path(a.out).with_suffix(".html").write_text(to_html(claims, paper_id))
    print(f"{len(claims)} gap-claims -> {a.out}")


if __name__ == "__main__":
    main()
