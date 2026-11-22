# Project: GapTrace (code name gapverify): evidence-grounded research-gap verification
GapTrace is a research-intelligence framework: given a research problem or idea it maps the field, verifies which
research gaps are still open, and produces an evidence-grounded blueprint (what can be done and how, e.g. cutting cost or
model size). Reports must rest on verified evidence and analysis, not on LLM-generated text.

This repository is the early code for three of its eight engines at BASELINE level (E2, E4, E5) plus the shared evidence
store. The full workflow, engine types and gates are in README.md section 1 (design); what is built is in section 2.
Do not describe planned features as built. Phase 1 / Phase 2 prototypes: `gapverify/prototype/`.

Base paper (journal): Zhang et al. 2023, "Automatic recognition and classification of
future work sentences from academic articles in a specific domain", Journal of
Informetrics 17(1), 101373. Reference code: github.com/xiangyi-njust/FWS.
Stage-4 reference: scite (Quantitative Science Studies). Preprints (ClaimFlow,
SemanticCite, TACV, GAPMAP) are related work only.

WORKFLOW (a non-linear dependency graph, not a linear pipeline)
- Engines: E1 problem & domain, E2 literature discovery, E3 landscape & saturation, E4 evidence & gap extraction,
  E5 temporal gap verification, E6 idea & prior-art, E7 technical planning, E8 validation & opportunity.
- E2 and E3 run in parallel; E4 runs per paper; E6 and E7 co-evolve in a capped loop (max iterations + explicit stopping
  criteria); gates G1 (recall), G2 (gap status), G3 (valid and feasible); feedback loops; a shared evidence store.
- Code map: E2 = corpus, s2client; E4 = ingestion, labeling, gapclaim, prototype/gapcues; E5 = retrieval, relations,
  verdict, prototype/phase2; shared evidence store = evidence. E1, E3, E6, E7, E8, the orchestrator and the gates are not built.
- Component notes: relations.py classifies gap-claim [SEP] context [SEP] citing_claim (SciBERT, sin/cos date-difference
  encoding); it is untrained and its output is an evidence feature only.

ENGINE TYPES AND OUTPUT RULES (fixed; change only by explicit team decision, then log it)
- E1 is a classifier-based engine (hierarchical multi-label classification, confidence, ambiguity detection). It is NOT an agent.
- Agentic parts: E5, E7 and the orchestrator only. Other engines are pipelines or models.
- An agent may decide what to investigate; final gap statuses and experimental measurements come from structured
  evidence and reproducible logic, not LLM text.
- E8 has NO combined or final opportunity score or formula. It reports separately: research-gap validity and evidence
  strength; novelty and prior-art overlap; technical feasibility; expected performance improvement; data and compute
  requirements; experimental testability; publication or patent potential.
- E3 saturation is a multi-dimensional profile (field size, activity, maturity, competition, diversity), never one score;
  never turn a raw paper count into a saturation score.
- Every output statement is labelled FACT (quoted from a source), CONCLUSION (derived by our rules) or HYPOTHESIS.

STATUS RULES (GapTrace correction 3, 2026-11-01)
- Statuses: Open, Partially Addressed, Resolved, Undetermined. Nothing else.
- Relation labels (SUPPORT, EXTEND, QUALIFY, REFUTE, BACKGROUND) are evidence FEATURES for condition-level
  verification, never a status. REFUTE does not mean Resolved.
- No evidence => Undetermined, never Open. If a gap stays Undetermined after targeted searches, E6/E7 may proceed
  provisionally and must carry the uncertainty forward; never silently treat it as Open.
- SUPERSEDED, do not use: REFUTE->Closed, SUPPORT->Still Open, EXTEND/QUALIFY->Partially Addressed, and the status
  names Closed / Still Open / Uncertain. The new rules are `verdict.condition_status` and `aggregate_conditions`
  (used by prototype/phase2.py). The old mapping (`verdict.aggregate`, `RELATION_TO_STATUS`, `tune_tau`), `pipeline.py`
  and `evaluation.py` still use it and must be rewritten; do not build on them.

RULES
- Never invent results, metrics, citations or papers. Every number must come from a run.
- Never read, train on or tune against the test split or data/ground_truth.
- Split by paper, never by sentence. Fix random seeds.
- Every non-Undetermined status must carry at least one evidence ID, enforced in code.
- Evidence store is versioned + provenance-preserving: source, retrieval timestamp, processing
  step on every row; append new versions, never overwrite (correction 8).
- E4 should also extract contributions, settings/datasets, performance claims, limitations,
  assumptions and evaluation conditions (correction 2) — E5 needs them. Not built yet.
- Log every assumption or simplification in docs/DECISIONS.md (continue its numbering; keep history, mark superseded
  entries "SUPERSEDED by #N").
- Each component runs on its own with a CLI entry point and has tests (no network in tests).
- Docs describe only what the code does: requirements.txt lists only packages the code imports, at tested versions;
  planned technology goes in requirements-planned.txt (commented out) and in README "Planned target stack", never as implemented.
- Python 3.10+ intended, tested only on 3.14.2. Stack in use: PyMuPDF, scikit-learn, rank-bm25, requests, PyTorch +
  Hugging Face transformers, SQLite, pytest.
