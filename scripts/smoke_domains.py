"""Phase 5 smoke runs through the UI path (docs/DOMAIN_EXPANSION_LOG.md).

Each idea is posted to the running UI server's API (/api/runs, live mode, domain "auto") one
at a time, exactly as the start form does. When a job ends the script reads its run folder and
records what was observed: domain and snapshot, whether it stopped early, gap statuses,
UNDETERMINED count, quote verification counts and run time. Nothing is tuned or filtered;
rows are appended to runs/eval_scope/smoke_domains.jsonl as they finish, so a rerun resumes.

    uv run python scripts/smoke_domains.py --port 8767
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

IDEAS: list[tuple[str, str]] = [
    ("D2 nlp", "Reduce hallucinations in retrieval-augmented question answering by reranking "
               "retrieved passages with a cross-encoder and abstaining when no passage "
               "supports the answer."),
    ("D1 scm", "Forecast weekly product demand for a retail supply chain with a temporal "
               "fusion transformer and use the forecasts to set inventory reorder points."),
    ("D3 health 1", "Use a convolutional neural network to detect diabetic retinopathy from "
                    "retinal fundus photographs taken with low-cost smartphone cameras in "
                    "rural clinics."),
    ("D3 health 2", "Predict sepsis onset in intensive care patients six hours early from "
                    "routinely collected vital signs and lab values using a recurrent neural "
                    "network."),
    ("D4 cyber 1", "Detect zero-day network intrusions by training an autoencoder only on "
                   "normal traffic flows and flagging flows with high reconstruction error."),
    ("D4 cyber 2", "Classify phishing websites in real time from the URL text and page HTML "
                   "using a lightweight transformer that runs inside the browser."),
    ("D5 iot 1", "Forecast next-day solar power output for a rooftop installation from weather "
                 "forecasts with a gradient-boosted model running on a Raspberry Pi."),
    ("D5 iot 2", "Compress a keyword-spotting neural network with quantization and pruning so "
                 "it runs on a microcontroller with under 256 KB of memory."),
    ("outside", "Study how Roman architectural techniques such as concrete vaults influenced "
                "the design of Renaissance churches in Florence."),
]
OUT = Path("runs/eval_scope/smoke_domains.jsonl")


def observe(name: str, idea: str, job: dict[str, Any], runs: Path) -> dict[str, Any]:
    row: dict[str, Any] = {"name": name, "idea": idea, "job_id": job["job_id"],
                           "status": job["status"], "error": job.get("error"),
                           "run_id": job.get("run_id"), "elapsed_min":
                           round((job.get("elapsed_s") or 0) / 60, 1),
                           "export_allowed": job.get("export_allowed")}
    run_dir = runs / str(job.get("run_id") or "")
    if not job.get("run_id") or not (run_dir / "summary.json").exists():
        row["stopped_early"] = True
        return row
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    route = s.get("snapshot_routing") or {}
    statuses = Counter(v["status"] for v in s.get("verdicts", []))
    incomplete = s.get("incomplete_gaps") or {}
    contracts = run_dir / "contracts"
    ev = json.loads((contracts / "EvidenceRecord.json").read_text(encoding="utf-8")) \
        if (contracts / "EvidenceRecord.json").exists() else []
    rep = json.loads((contracts / "Report.json").read_text(encoding="utf-8"))[0] \
        if (contracts / "Report.json").exists() else {}
    checks = rep.get("citation_checks", [])
    e6 = [d for d in json.loads((run_dir / "details.json").read_text(encoding="utf-8"))
          if d.get("engine") == "e6_align"] if (run_dir / "details.json").exists() else []
    row.update({
        "domain": route.get("domain"), "via": route.get("via"), "rule": route.get("rule"),
        "e1_label": route.get("e1_label"), "similarities": route.get("similarities"),
        "snapshot_id": s.get("corpus_snapshot_id"),
        "banner": (s.get("domain") or {}).get("banner"),
        "stopped_early": job["status"] != "finished",
        "gap_statuses": dict(statuses), "incomplete_gaps": len(incomplete),
        "incomplete_reasons": sorted({r[:80] for r in incomplete.values()}),
        "undetermined": statuses.get("UNDETERMINED", 0),
        "evidence_quotes_verified": sum(1 for e in ev if e.get("quote_verified")),
        "evidence_quotes_total": len(ev),
        "report_quotes_verified": sum(1 for c in checks if c.get("quote_verified")),
        "report_quotes_total": len(checks),
        "gap_specificity": {k: v for k, v in (s.get("gap_specificity") or {}).items()
                            if k != "rejected"},
        "gap_candidates_rejected": len((s.get("gap_specificity") or {}).get("rejected", [])),
        "claims": len(e6),
        "llm_calls": {p: r.get("calls") for p, r in (s.get("llm_calls") or {}).items()},
    })
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--as-of", default="2026-12-01")
    ap.add_argument("--snapshot", default="S-b52ec2bcfe23c873")
    ap.add_argument("--only", nargs="*", default=None, help="names to run")
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    done = set()
    if OUT.exists():
        done = {json.loads(line)["name"] for line in OUT.read_text(encoding="utf-8").splitlines()
                if line.strip()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for name, idea in IDEAS:
        if name in done or (args.only and name not in args.only):
            continue
        job = httpx.post(f"{base}/api/runs", json={
            "idea_text": idea, "as_of": args.as_of, "snapshot": args.snapshot,
            "mode": "real", "domain": "auto"}, timeout=30).json()
        print(f"{time.strftime('%H:%M:%S')} {name}: job {job['job_id']}", flush=True)
        while job["status"] in ("queued", "running"):
            time.sleep(20)
            try:
                job = httpx.get(f"{base}/api/runs/{job['job_id']}", timeout=30).json()
            except httpx.HTTPError:
                continue
        row = observe(name, idea, job, Path("runs"))
        with OUT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{time.strftime('%H:%M:%S')} {name}: {row['status']} domain={row.get('domain')}"
              f" snapshot={row.get('snapshot_id')} gaps={row.get('gap_statuses')} "
              f"incomplete={row.get('incomplete_gaps')} {row['elapsed_min']} min", flush=True)


if __name__ == "__main__":
    main()
