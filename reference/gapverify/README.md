# GapTrace / gapverify: evidence-grounded research-gap verification

**GapTrace** is a research-intelligence framework: given a research problem or idea, it maps the field, verifies which
research gaps are still open, and produces an evidence-grounded blueprint of what can be done and how. This repository
(`gapverify`) is the **early code for three of its eight engines (E2, E4, E5) at baseline level**, plus the shared
evidence store. The other five engines and the orchestrator are design only.

**No accuracy or performance metric exists yet.** Nothing in this repository has been evaluated against ground truth;
every number you quote must come from your own run on your own labelled data.

Base paper (journal): Zhang et al. (2023), *Automatic recognition and classification of future work sentences from
academic articles in a specific domain*, Journal of Informetrics 17(1), 101373. We extend future-work recognition to
gap-claims and add citation-based verification; this is not a replication (DECISIONS #1). See CLAUDE.md for the rules.

## 1. Workflow: eight engines in a dependency graph (design)

GapTrace is a **non-linear dependency graph**, not a pipeline. Statuses of this section: **design (HYPOTHESIS until
built)**, except where the prototype section (§2) says what exists.

| Engine | Job | Type | Built here? |
|---|---|---|---|
| **E1** Problem & domain | Hierarchical, multi-label domain classification (reuse arXiv categories or OpenAlex topics), confidence estimation, ambiguity detection | **Classifier-based engine, not an agent** | no |
| **E2** Literature discovery | Multi-source search (arXiv, Semantic Scholar, OpenAlex), dedupe, parsing, citation expansion, recall estimate | Pipeline | baseline only (arXiv download + Semantic Scholar citations) |
| **E3** Landscape & saturation | Field size, activity, maturity, competition, approach diversity; judged relative to field size | Pipeline / statistical models | no |
| **E4** Evidence & gap extraction | Gap claims plus contributions, settings and datasets, performance claims, limitations, assumptions, evaluation conditions; per-paper fan-out; source-linked | Pipeline / models | baseline only (ingestion + rule-based gap cues) |
| **E5** Temporal gap verification | Closure conditions per gap, later citing papers, hybrid retrieval, citation-relation features, condition-level status | **Agentic** | baseline only (fixed script, not an agent) |
| **E6** Idea & prior-art | Contribution-level novelty against prior art (problem, mechanism, technical contribution, evaluation setting, demonstrated capabilities), gap fit | Pipeline / models | no |
| **E7** Technical planning | How to build it: design options, cost, model size, data, optimisation hypotheses with measurable metrics | **Agentic** | no |
| **E8** Validation & opportunity | Baselines, metrics, ablations, feasibility, publication/patent screening | Pipeline | no |
| Orchestrator | Routing, gates, loop caps | **Agentic** | no |
| Shared evidence store | Versioned, provenance-preserving store for all engines | Database | baseline (SQLite) |

E5, E7 and the orchestrator are the only agentic parts. An agent may decide **what to investigate next**, but final gap
statuses and experimental measurements must come from structured evidence and reproducible logic, never from LLM text.

**Dependencies.**
- Hard order: E1 → E2 → E4 → E5 → (E6, E7) → E8.
- **E2 and E3 run in parallel** and share context. E3 starts on the first corpus snapshot and refines as the corpus
  grows. E3 feeds E6 and E8 as context without blocking them.
- **E4 runs one worker per paper.**
- **E6 and E7 co-evolve** in a capped loop: a maximum iteration count (not yet set) and explicit stopping criteria (not
  yet defined), so the loop cannot keep reshaping an idea to chase a novelty number.

**Gates and feedback loops.** Round caps are working defaults from the 2026-11-01 baseline, to be tuned, none implemented.
- **G1, recall plateau.** E3's coverage estimate can send E2 back to expand or refine the corpus and queries (default max 3 rounds).
- **G2, gap status.** Open or Partially Addressed gaps go to E6 and E7. Resolved gaps are kept as prior art.
  Undetermined gaps go to targeted search (default max 2 rounds). E5 can also ask E4 to re-extract from full text.
- **G3, valid and feasible?** Yes: proceed to E8 and then the blueprint. No, or a failed baseline or ablation: back to E7.
  Prior art found: back to E6. Loops are capped.

**Statuses and evidence rules.**
- Statuses are exactly **Open, Partially Addressed, Resolved, Undetermined**.
- Citation relations (SUPPORT, EXTEND, QUALIFY, REFUTE, BACKGROUND) are **evidence features** for condition-level
  verification, never a status. REFUTE does not mean Resolved.
- **No evidence means Undetermined**, never Open. If a gap stays Undetermined after the targeted searches, E6 and E7 may
  proceed **provisionally** and must **carry the uncertainty forward**. They must never silently treat it as Open.
- Every non-Undetermined status carries at least one evidence ID (enforced in code, `verdict.enforce_evidence`).
- **Shared evidence store:** versioned; every row keeps source, retrieval timestamp and processing step; nothing is overwritten.
- **Output labels:** every statement in a GapTrace report is labelled **FACT** (quoted from a source), **CONCLUSION**
  (derived by our rules) or **HYPOTHESIS** (unverified). The Phase 2 reports do this.

**E8 and saturation, fixed rules.** E8 has **no combined or final opportunity score and no formula**. It reports these
dimensions separately: research-gap validity and evidence strength; novelty and prior-art overlap; technical feasibility;
expected performance improvement; data and compute requirements; experimental testability; publication or patent
potential. E3's saturation output is a **multi-dimensional profile** (field size, activity, maturity, competition,
diversity), never one score, and a raw paper count is never turned into a saturation score. E1 is not an agent and E8 has
no composite score unless the team explicitly decides otherwise (DECISIONS #39–#40).

The team's workflow diagram tags E1 as an Agent and shows a "Final opportunity score" under E8. Both are errors; this text
overrides the diagram.

## 2. Prototype status (2026-11-02, nothing newer)

**What works end to end, with no model training.** Only E2, E4 and E5 baselines exist.
- **Phase 1** (`python -m gapverify.prototype.phase1 --paper <arxiv_id|pdf> --out runs/<name>/`): arXiv download →
  ingestion → typed rule-based gap cues → later citing papers from Semantic Scholar (cached, paged, `date_suspect` flag,
  contexts first) → candidate evidence per gap → append-only SQLite with provenance → `phase1.json`. Phase 1 verifies nothing.
- **Phase 2** (`python -m gapverify.prototype.phase2 --run runs/<name>/`): one auto-drafted closure condition per gap →
  off-the-shelf NLI → condition-level status with hand-set thresholds → `phase2.json`, `report.md`, `report.html`
  (FACT / CONCLUSION / HYPOTHESIS labels). Each run also keeps `report.<run_id>.md` / `.html`, which later runs never
  overwrite. Per gap the output gives `max_entail_all`, `max_entail_eligible` ("none" when no passage is eligible) and
  eligible/total passages, with the reason for every blocked high score. Passages that describe the source paper, and citation contexts, can never
  support Resolved or Partially Addressed (DECISIONS #37–#38). Known false positives go in `runs/<name>/review.json`.
- **Runs:** `runs/internet_augmented_lm`, `runs/classic`, `runs/calibration_stress` (2 + 5 + 6 gaps; one more gap was
  excluded by hand as a false positive). After the source-description filter **every gap is Undetermined**: no usable
  closure evidence was retrieved. That is not evidence that any gap is open. The earlier wrong verdicts are kept as a
  documented failure in `docs/PROTOTYPE_NOTES.md`.

**What is baseline only (not the planned component):**
- Gap extraction is **untrained, rule-based regex cues** (`prototype/gapcues.py`), not the planned SciBERT classifier.
- Closure conditions are **auto-drafted from one template and unreviewed**.
- The NLI model (`cross-encoder/nli-deberta-v3-small`) is **used off the shelf and not tuned** to this task.
- **The three papers were chosen because the cues fire on them**, so the runs say nothing about recall.
- **No accuracy has been measured.** There is no ground truth.
- Evidence comes only from Semantic Scholar citation contexts and abstract sentences (no full text, no dense model;
  TF-IDF stands in for it). Phase 1 ranks citation contexts first, so few abstract claims reach Phase 2.
- E5 is a fixed script. No agent decides what to investigate, and there are no gates, loops or orchestrator.
- E4 extracts only gap cues and own-limitation/future-work sentences, not contributions, settings, performance claims
  or assumptions.

**Planned, not built (one line each):**
- **E1:** classify the input problem into arXiv / OpenAlex topics with confidence and an ambiguity check.
- **E3:** a multi-dimensional landscape and saturation profile across several databases (no single score).
- **E6:** contribution-level novelty and prior-art comparison.
- **E7:** technical planning (design options, cost, model size, data) with measurable hypotheses.
- **E8:** baselines, ablations, feasibility and publication screening, reported as separate dimensions.
- **Orchestrator, gates G1–G3, capped loops, trained models, condition-level labelled data and evaluation.**

## 3. Tech stack

### Currently used (verified from the code's imports, 2026-11-12)

| Technology | Used for | Where |
|---|---|---|
| Python (tested on 3.14.2) | everything | all |
| PyMuPDF (`pymupdf`) | PDF → text blocks → sentences | `ingestion.py` |
| `requests` | arXiv API + PDF download; Semantic Scholar Graph API | `corpus.py`, `s2client.py` |
| SQLite (`sqlite3`, standard library) | API cache and the append-only evidence store | `evidence.py` |
| `rank-bm25`, scikit-learn (TF-IDF), NumPy | BM25 + TF-IDF retrieval; stoplists; baseline classifier | `retrieval.py`, `gapclaim.py` |
| PyTorch + Hugging Face `transformers` | Phase 2 NLI inference with `cross-encoder/nli-deberta-v3-small`, used off the shelf | `prototype/phase2.py` |
| PyTorch + `transformers` (training code) | SciBERT gap-claim and relation classifiers. **Never trained here**; tests run them only on a tiny random BERT | `gapclaim.py`, `relations.py` |
| `pytest` | offline tests (APIs mocked; the Phase 1/2 tests block network access) | `tests/` |
| Standard library | `argparse` CLIs, `xml.etree` (arXiv feed), `hashlib`, `html` (reports) | various |

External services actually called in the runs: arXiv (metadata, authors, PDFs), Semantic Scholar Graph API
(unauthenticated: it often returns HTTP 429; `S2_API_KEY` is supported), Hugging Face Hub (model download).

**Optional, not used by Phase 1/2:** `llm.py` can propose bootstrap labels through the Anthropic Messages API (plain
`requests`, needs `ANTHROPIC_API_KEY` and `GAPVERIFY_LLM_MODEL`); a human corrects every proposal. `retrieval.py` has lazy
`sentence-transformers` code paths (dense embedder, cross-encoder) that are **not installed and never run**.

**Not used anywhere:** no web framework, server database, vector database, task queue, agent framework, experiment
tracker, container or cloud service.

### Planned target stack (NOT implemented; nothing here is installed or imported)

A target, not a list of mandatory dependencies; where the plan offers a choice (Celery or SQS, FAISS or pgvector), pick
one per deployment and do not run both. Package names are in `requirements-planned.txt` (all commented out, untested).
The stage grouping follows the plan's staged roadmap; assigning libraries to stages is our reading of its stage goals.

- **Stage 1: research-engineering foundation.** Complete the eight engines; train and evaluate scientific text
  classifiers; hybrid retrieval and reranking; condition-level gap verification; structured reports; evaluation on
  human-reviewed data. Tools: PyTorch, Hugging Face Transformers, Sentence Transformers, cross-encoders (BGE / MS MARCO
  baselines), scikit-learn, SciBERT / DeBERTa-v3, BM25 + dense embeddings (E5 / BGE / SPECTER2) with RRF fusion,
  PyMuPDF + GROBID, OpenAlex + Semantic Scholar, BERTopic + HDBSCAN, NetworkX, Pandas / Polars, FAISS (or pgvector).
- **Stage 2: production-oriented engineering.** FastAPI, PostgreSQL + pgvector, Redis, background workers (Celery),
  LangGraph checkpointing with bounded agent workflows, Docker Compose, automated tests, MLflow, AWS S3 and cloud monitoring.
- **Stage 3: advanced data and infrastructure.** Apache Airflow (scheduled ingestion, corpus refresh, evaluation runs),
  AWS SQS, ECS / Fargate, Terraform, Prometheus + Grafana, OpenTelemetry, retrieval and inference optimisation.
- **Stage 4: advanced AI research extensions.** Fine-tuned retrieval and reranking, graph models (GraphSAGE / GAT, only
  after NetworkX baselines show a need), advanced temporal reasoning, calibrated uncertainty and selective prediction,
  multi-objective technical optimisation (Pareto trade-offs, no single improvement score), adaptive agent planning.
- **Also in the plan:** DVC (data versioning), GitHub Actions (CI/CD), Evidently AI (drift monitoring).
- **Plan's own advice:** LangGraph first, Airflow later; Docker, MLflow and a measured benchmark before Kubernetes or
  Kafka; no technology without a measurable purpose.

**Open question for the team:** the plan lists LLM-assisted steps (decomposing closure conditions, structured extraction).
The project rule says final statuses and reports must rest on verified evidence and reproducible logic, not LLM-generated
text. Whether and where LLM calls are allowed has not been decided.

## 4. Install and test

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```
- Versions in `requirements.txt` are exact pins tested only on Python 3.14.2 (Windows). On another Python (for example
  Colab) pip may not resolve them; relax the pins and re-run the tests.
- `pytest -q` is offline. The Phase 2 tests use a stub NLI model, so the Hugging Face model wrapper itself has no test.
- The first Phase 2 run downloads the NLI model from the Hugging Face Hub.
- `sentencepiece` / `protobuf` are **not** needed (DECISIONS #41).
- For Phase 1 set `S2_API_KEY` if you have one; otherwise use `--s2-retries 20`.

## 5. Module map

| Module | Role | Engine | State |
|---|---|---|---|
| `corpus.py` | arXiv metadata, authors, PDF download | E2 | used in the runs |
| `s2client.py` | Semantic Scholar citing papers (paged, cached, `date_suspect`, contexts first) | E2 | used in the runs |
| `ingestion.py` | PDF → section-tagged sentences (ligature fix) | E4 | used in the runs |
| `labeling.py` | regex bootstrap labels, sampling, review CLI, paper-level split, kappa | E4 | tested on synthetic data; no human labelling done |
| `gapclaim.py` | SciBERT / TF-IDF gap-claim classifier code | E4 | untrained, no labelled data |
| `prototype/gapcues.py`, `phase1.py` | typed gap cues; Phase 1 CLI | E4 / E2 | used in the runs |
| `evidence.py` | SQLite store (cache, runs, papers, gaps, evidence, derived) | store | used in the runs |
| `retrieval.py` | `PooledIndex` (Phase 1) and the older per-paper `HybridRetriever` | E5 | `PooledIndex` used |
| `prototype/phase2.py` | conditions, NLI, status, reports | E5 | used in the runs |
| `verdict.py` | `condition_status`, `aggregate_conditions`, `enforce_evidence` (new rules, used by Phase 2); `aggregate`, `RELATION_TO_STATUS`, `tune_tau` (**old mapping, superseded**, used only by `pipeline.py`) | E5 | mixed |
| `relations.py` | relation classifier code (SUPPORT / EXTEND / QUALIFY / REFUTE / BACKGROUND as evidence features) | E5 | untrained, not used by Phase 1/2 |
| `pipeline.py` | older end-to-end script built on the old status mapping | legacy | not GapTrace-conformant; needs a rewrite |
| `evaluation.py` | metrics harness on the old three-status labels | legacy | not updated to the four statuses; no ground truth exists |
| `llm.py` | optional LLM label proposals | E4 | optional, unused by the runs |

Layout: `gapverify/` code, `tests/`, `docs/`, `data/` (`raw_pdfs/`, `labeled/`, `ground_truth/`, `processed/`),
`runs/<name>/` outputs, `notebooks/colab_train.ipynb` (training scaffold), `requirements*.txt`.

## 6. Roadmap for the trained components (nothing below has been run)

1. `python -m gapverify.corpus --category cs.CL --n 300 --max-year 2023`: download a corpus (Phase 1 only fetched single papers).
2. `python -m gapverify.ingestion data/raw_pdfs data/processed/sentences.jsonl`: check about 20 outputs by eye.
3. Finish `docs/guideline.md` (a draft you own). Two annotators label the same ~50 sentences, then run `python -m gapverify.labeling kappa`.
4. `python -m gapverify.labeling bootstrap ...`, then `sample`, then `review` (label 500–1000 sentences), then `split` (split by paper).
5. `python -m gapverify.gapclaim baseline ...`, then `train` on a GPU (`notebooks/colab_train.ipynb`).
6. Relation data: `gapverify.relations.build_triples` and `sample` (targeted sampling; rare classes such as REFUTE are rare, DECISIONS #12),
   label by hand, split by paper, train the relation classifier with and without `--temporal`, report both.
7. Condition-level verification: build closure conditions with human review and condition-level labels, then tune the
   Phase 2 thresholds on the dev split only. This replaces the old `tune_tau` / `pipeline.py` path.
8. Update `evaluation.py` to the four statuses, build the hand-made ground truth, evaluate. Touch the test split once, last.

## 7. Documentation index

- `CLAUDE.md`: project description and rules. `docs/DECISIONS.md`: every assumption and simplification, with superseded
  entries marked. `docs/PROTOTYPE_NOTES.md`: hand-read Phase 2 verdicts. `docs/guideline.md`: labelling guideline (DRAFT).
- Known docs-versus-code mismatches left on purpose (docs-only update, DECISIONS #42): `docs/ground_truth_template.csv` and
  `evaluation.py` still use the old labels (Closed / Partially Addressed / Still Open); module docstrings in `verdict.py`,
  `pipeline.py` and `retrieval.py` still describe the old mapping or mention ChromaDB.
