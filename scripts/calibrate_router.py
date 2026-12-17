"""Embedding similarities behind the router's fallback threshold (orchestration/routing.py).

Probe ideas written for this check (no gold rows): three per registry domain and several from
outside all five. For each probe the script prints the best domain and its cosine similarity
(the snapshot embedder, max over each domain's description and seed queries) and writes
runs/eval_scope/router_calibration.json. SIM_MIN is then set by eye between the in-domain and
outside groups; the choice is recorded in docs/DOMAIN_EXPANSION_LOG.md, Phase 3.

    uv run python scripts/calibrate_router.py
"""

from __future__ import annotations

import json
from pathlib import Path

from core.config.settings import get_settings
from engines.e2_corpus.build import load_domains
from orchestration.routing import similarities
from orchestration.services import make_embedder

PROBES: dict[str, list[str]] = {
    "scm": [
        "Forecast weekly demand for a grocery chain with gradient boosting to cut stockouts.",
        "Use reinforcement learning to set reorder points in a multi-echelon inventory network.",
        "Predict supplier delivery delays from purchase-order history to reduce disruptions.",
    ],
    "nlp": [
        "Rerank retrieved passages with a small cross-encoder before a language model answers.",
        "Calibrate a large language model's confidence so it abstains on unanswerable questions.",
        "Compress long documents so a transformer can answer questions over 100k-token inputs.",
    ],
    "healthcare_medical_ai": [
        "Detect pneumonia on chest X-rays with a convolutional network trained on public data.",
        "Predict 30-day hospital readmission from electronic health records.",
        "Classify arrhythmias from single-lead ECG recordings on a wearable device.",
        "Early detection of breast cancer using microwave radiometry",
    ],
    "cybersecurity_ml": [
        "Detect network intrusions in flow records with an autoencoder trained on normal traffic.",
        "Classify Android malware from API call sequences with a graph neural network.",
        "Flag phishing emails using a fine-tuned text classifier and URL features.",
    ],
    "iot_edge_smart_energy": [
        "Run a keyword-spotting neural network on a microcontroller under 256 KB of RAM.",
        "Forecast household electricity load one day ahead with a temporal convolution network.",
        "Detect faulty sensors in an IoT network with lightweight anomaly detection at the edge.",
    ],
    "outside": [
        "Trace the influence of Roman architecture on Renaissance church design.",
        "Estimate crop yield from satellite images and soil moisture.",
        "Compose folk-style melodies and study how listeners rate their emotion.",
        "Improve catalysts for ammonia synthesis at low pressure.",
        "Survey how remote work changed urban housing prices.",
    ],
}


def main() -> None:
    settings = get_settings()
    registry = load_domains(settings.domains_file)
    embedder = make_embedder(settings)
    rows = []
    for group, ideas in PROBES.items():
        for idea in ideas:
            scores = similarities(idea, registry, embedder.embed,
                                  settings.embedder_query_instruction)
            best = max(scores, key=lambda n: (scores[n], n))
            rows.append({"group": group, "idea": idea, "best": best,
                         "best_score": scores[best], "scores": scores})
            print(f"{group:22s} best={best:22s} {scores[best]:.4f}  {idea[:60]}")
    inside = [r["best_score"] for r in rows if r["group"] != "outside"]
    outside = [r["best_score"] for r in rows if r["group"] == "outside"]
    summary = {"inside_min": min(inside), "inside_max": max(inside),
               "outside_min": min(outside), "outside_max": max(outside),
               "inside_correct": sum(r["best"] == r["group"] for r in rows
                                     if r["group"] != "outside"),
               "inside_total": len(inside)}
    print(json.dumps(summary, indent=1))
    out = Path("runs/eval_scope/router_calibration.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows,
                               "embedder": settings.embedder_model}, indent=1),
                   encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
