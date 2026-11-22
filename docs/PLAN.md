# GapTrace: Final Implementation Plan

Nov 22, 2026 · @Ananya

## 1. Goal, scope and deadline

By **Mon 14 Dec 2026**, GapTrace runs end to end on Shreyas's laptop for two domains and reports measured results on a hidden test set. Code freezes on **Wed 9 Dec**. The demo falls in the week of 14 to 20 Dec. Everything not listed below becomes documented future work, not half-built code.

**What ships**

- Input: a free-text idea, optional constraints (data, compute, expertise) and an as-of date.
- E1 to E8 as defined in section 2, wired as one LangGraph workflow behind a FastAPI backend and a minimal React UI.
- A corpus for two domains: AI and ML methods in supply chain management (demand forecasting, inventory, logistics and routing, supplier risk), and retrieval-augmented and efficient language models.
- Gap verification with frozen closure conditions, an invalid-at-source check, condition-level states, deterministic aggregation, residual gaps and a bounded retry loop.
- Claim-level idea assessment: anticipation, gap alignment, gap outcome and contestedness, plus advisory feasibility.
- A templated report in which every claim cites a verified quote.
- An evaluation of retrodiction on a gold set, compared with baselines.

**Deferred (future work, kept in the design)**

- Airflow corpus refresh: replaced by a rebuild script.
- Qdrant and GROBID.
- AWS deployment.
- Training a citation-relation classifier.
- Fine-tuning any model unless its baseline measurably fails.
- E3 beyond a descriptive panel.
- The E6 and E7 revision loop.
- User accounts and DOCX export.

**If time runs short, cut in this order:** UI polish, then E7, then E3, then E6 depth. Never cut E5 or the evaluation, because they are the research contribution.

## 2. Frozen agreements

These decisions are final for the demo. Changing one needs an entry in `docs/DECISIONS.md` approved by Shreyas. They replace any conflicting wording in the member plans of 13 Nov.

### 2.1 Methodology safeguards (non-negotiable)

1. No retrieved evidence never means OPEN.
2. A high NLI score never means CLOSED.
3. Citation relations are evidence features, never statuses.
4. Similarity never establishes contribution-level novelty. The output never says "novel".
5. An author-stated gap is a candidate until it is verified.
6. Every conclusion traces to a stored, verified quote.
7. Search coverage and retrieval limits are reported with every result.
8. UNDETERMINED and abstention are first-class outputs.
9. Contradicting evidence is kept, never discarded.
10. Closure conditions are frozen and timestamped before closure-candidate retrieval.
11. LLMs and NLI produce features. Only deterministic, versioned rules assign condition states and gap statuses.

### 2.2 Engine map (final)

| Engine | Methodology stage | What it does | Kind |
| --- | --- | --- | --- |
| E1 Idea formalization | Stage 1 | Contribution claims, technical facets, target-problem hypotheses, domain label, ambiguity flags | Pipeline (LLM + validation) |
| E2 Discovery and retrieval | Stage 2 | OpenAlex and Semantic Scholar discovery, OA PDFs, parsing, chunks, hybrid retrieval, citing papers; competitor and gap-source roles; time-stratified | Pipeline |
| E3 Landscape | Supporting | Descriptive counts by year and topic, plus coverage; no score of any kind | Pipeline (minimal) |
| E4 Evidence extraction | Stage 3 | Role-conditioned extraction with verified quotes; full-text vs abstract-only flag | Pipeline |
| E5 Gap formation and verification | Stages 4 and 5 | Gap clustering, t₀, eligibility, closure conditions, freeze, invalid-at-source check, temporal verification, lifecycle, residual gaps | Agentic loop over deterministic rules |
| E6 Idea alignment | Stage 6 A to D | Anticipation profile, gap alignment, gap outcome, contestedness, per claim | Pipeline |
| E7 Feasibility and plan | Stage 6 E | Separate feasibility dimensions and technical recommendations, advisory only | Pipeline (LLM) |
| E8 Report | Output | Templated report, citation and quote checks, wording linter | Deterministic |

In Thanuj's plan, "E6 improvement" becomes E7 recommendations and "E7 report" becomes E8. E5 owns gap formation (stage 4) because it owns the closure conditions that are frozen there.

### 2.3 Vocabularies (exact spellings)

| Field | Values |
| --- | --- |
| Gap status | OPEN, PARTIALLY\_ADDRESSED, CLOSED, UNDETERMINED, plus a separate `invalid_at_source` flag. NOT\_YET\_VERIFIED is a UI label only, not a verdict. |
| Condition state | UNMET, PARTLY\_MET, MET, UNDETERMINED |
| Condition review | DRAFT, VALIDATED, REJECTED, FROZEN |
| Evidence strength | DEMONSTRATED, CLAIMED, PROPOSED |
| Evidence adequacy | STRONG, MODERATE, WEAK, INSUFFICIENT |
| Anticipation | ANTICIPATED, PARTIALLY\_ANTICIPATED, NONE\_FOUND\_IN\_SCOPE |
| Gap alignment | DIRECT, ENABLING, NONE\_FOUND |
| Gap outcome | GROUNDED, TARGETS\_ADDRESSED\_PROBLEM, UNANCHORED |
| Paper role | COMPETITOR, GAP\_SOURCE, CLOSURE\_CANDIDATE |
| Citation relation (feature only) | SUPPORT, EXTEND, QUALIFY, REFUTE, BACKGROUND |

The terms Resolved, Still Open and Uncertain are retired everywhere, including in the prototype.

### 2.4 Stack

| Layer | Choice | Note |
| --- | --- | --- |
| Runtime | Python 3.12 via uv, on Windows | 3.14 is not used; several ML libraries lag on it |
| API | FastAPI, Pydantic v2, Server-Sent Events |  |
| Workflow | LangGraph | Airflow deferred |
| Database | PostgreSQL 16 + pgvector in Docker Compose | One database; Qdrant deferred |
| ORM | SQLAlchemy 2 + Alembic |  |
| HTTP | httpx with cache, retries and backoff |  |
| PDF | PyMuPDF with section heuristics | GROBID deferred |
| Embeddings | BAAI/bge-base-en-v1.5 via sentence-transformers | SPECTER2 comparison deferred |
| Lexical | rank\_bm25, rebuilt per corpus snapshot | Derived index, never the record |
| Fusion and rerank | RRF, then cross-encoder/ms-marco-MiniLM-L-6-v2 on the top 50 |  |
| NLI | cross-encoder/nli-deberta-v3-small (prototype baseline) | Base model only if time allows |
| Frontend | React, TypeScript, Vite, TanStack Query, Tailwind |  |
| Tests | pytest with recorded fixtures; no network in tests |  |

Postgres runs in Docker. The Python app and the UI run natively, so PyTorch can use the laptop GPU without Docker GPU setup.

### 2.5 Runtime LLM policy

- Claude Code is the development tool only. The running app calls free LLM APIs through one OpenAI-compatible client in `core/llm/`.
- Providers: Groq or Cerebras for bulk jobs, Google AI Studio (Gemini) for long context on public paper text only, and OpenRouter as a fallback. Exact model IDs are fixed in Phase 1 after checking what each free tier offers.
- Settings: temperature 0, Pydantic validation with one retry, and a disk cache keyed by provider, model, prompt hash and schema version.
- Every call is logged with its model ID. Keys live in `.env` only.

### 2.6 People

| Person | Role |
| --- | --- |
| Shreyas M N | Member 1 (architecture, integration) and Member 4 (E5). Drives Claude Code, reviews and merges everything. |
| Harshad Shreyansh Mugalolli | Member 1 (co) and Member 2. Literature API keys and supply chain gold rows. |
| Syed Sameer | Member 3. LLM keys and supply chain gold rows. |
| S Thanuj | Member 5. LLM keys, NLP gold rows and test ideas. |
| Ananya | Evaluation. Owns the hidden test set and the scoring sheet. |

## 3. Architecture

GapTrace is one modular monolith: a single Python backend, one PostgreSQL database and one LangGraph workflow. Engines are plain modules that exchange contract objects, so any engine can be tested alone with fixtures and swapped without touching the others.

&#91;embedded content: GapTrace workflow · 8 engines, 1 retry loop, 1 shared store\]

E5 is the only engine that assigns gap statuses. A gap left UNDETERMINED triggers a targeted search through E2 at most twice, then stays UNDETERMINED. E6 and E7 run in parallel on the verified gaps, and E8 assembles the report.

### 3.1 Layers and their one rule each

| Layer | Contents | Rule |
| --- | --- | --- |
| UI | React app | Shows statuses as text and icon; UNDETERMINED and NOT\_YET\_VERIFIED are never hidden |
| API | FastAPI with SSE progress | Thin: validates input, starts runs, reads results |
| Workflow | LangGraph state and graph | The only place that decides which engine runs next |
| Engines | E1 to E8 modules | Take and return contracts; never call each other directly |
| Adapters | LLM, NLI, embedder, reranker, scholarly APIs | Every one has a mock; engines never call a provider directly |
| Store | PostgreSQL + pgvector | Append-only verdicts; everything else is rebuildable from it |

### 3.2 Repository layout

```text
gaptrace/
  CLAUDE.md              rules for Claude Code
  docs/                  PLAN.md, DECISIONS.md, EVAL.md
  contracts/             Pydantic models, enums, ID functions (v1.0)
  core/                  config, db, migrations, llm client, cache, logging, provenance
  adapters/              nli, embedder, reranker, llm providers, scholarly APIs (+ mocks)
  engines/
    e1_idea/ e2_corpus/ e3_landscape/ e4_evidence/
    e5_verify/           formation, conditions, temporal, assess, aggregate
    e6_align/ e7_feasibility/ e8_report/
  orchestration/         LangGraph state and graph
  api/                   FastAPI routes and SSE
  web/                   React app
  eval/                  gold loaders, metrics, baselines, results
  data/                  gold/dev in repo; snapshots and PDFs git-ignored
  reference/gapverify/   old prototype, read-only
  tests/                 unit, contract, integration (fixtures, no network)
  docker-compose.yml     PostgreSQL 16 + pgvector
```

### 3.3 Workflow steps

1. **E1** turns the idea into claims and facets. High ambiguity is shown to the user as clarification questions; the run continues with the flags recorded.
2. **E2** discovers competitors and gap sources in time slices up to the as-of date, fetches open PDFs and indexes chunks. It repeats discovery with expanded queries at most twice while new relevant papers keep appearing.
3. **E4** extracts role-conditioned evidence from each paper; quotes that fail exact matching are dropped.
4. **E5** forms gaps, sets t₀, freezes conditions, checks invalid-at-source, retrieves later evidence per condition, assesses and aggregates.
5. **E6** and **E7** assess each idea claim against the verified gaps.
6. **E8** builds the report; export is blocked if any check fails.

## 4. Contracts and IDs

Every module talks only through these Pydantic v2 models in `contracts/`, schema version **1.0**, frozen at the end of Phase 0. Every record carries `run_id` where it is run-scoped, `created_at`, `producer` (engine and version) and `is_mock`.

### 4.1 Contracts

| Contract | Key fields | Producer → consumer |
| --- | --- | --- |
| RunContext | run\_id, as\_of\_date, corpus\_snapshot\_id, config\_hash | Orchestrator → all |
| IdeaProfile | idea\_id, text, constraints, claims\[\] (claim\_id, text, facets\[\]), target\_problems\[\], domain\_labels\[\] with confidence, ambiguity\_flags\[\] | E1 → E2, E6, E7 |
| PaperRecord | paper\_id, doi, arxiv\_id, openalex\_id, s2\_id, title, authors, venue, first\_version\_date, published\_date, date\_source, version\_links, retraction\_status, oa\_pdf\_url, license | E2 → all |
| PaperRole | run\_id, paper\_id, role (COMPETITOR, GAP\_SOURCE, CLOSURE\_CANDIDATE), reason | E2 → E4, E5, E6 |
| Document | document\_id, paper\_id, sha256, parser, parser\_version, has\_full\_text, parse\_status, warnings | E2 → E4 |
| Chunk | chunk\_id, document\_id, paper\_id, section, page\_start, page\_end, char\_start, char\_end, text, chunker\_version | E2 → E4, E5, E6 |
| RetrievalHit | chunk\_id, paper\_id, channel (citation, lexical, dense, hybrid, expansion), bm25, dense, rrf\_rank, rerank\_score, query\_id | E2 → E5, E6 |
| EvidenceRecord | evidence\_id, paper\_id, chunk\_id, evidence\_type, quote, char\_start, char\_end, quote\_verified, abstract\_only, rationale (implicit gaps only), extractor\_version, confidence | E4 → E5, E6, E8 |
| GapObject | gap\_id, statement, evidence\_ids\[\], source\_paper\_ids\[\], t0, specificity\_ok, corroboration\_count, eligible, eligibility\_reason, parent\_gap\_id (for residuals), version | E5 → E6, E8 |
| ClosureCondition | condition\_id, gap\_id, text, scope, setting, metric, comparison, or\_group, required, review\_state, frozen\_at, version | E5 → E5, E6 |
| ConditionAssessment | condition\_id, as\_of, state, adequacy, evidence\_strength, support\_ids\[\], counter\_ids\[\], nli\_scores, reason\_codes\[\], rule\_version | E5 → E8 |
| GapVerdict | gap\_id, as\_of, status, invalid\_at\_source, assessment\_ids\[\], residual\_gap\_id, search\_rounds, coverage\_notes, rule\_version | E5 → E6, E8 |
| ClaimAssessment | claim\_id, anticipation, anticipating\_paper\_ids\[\], gap\_alignment, aligned\_condition\_ids\[\], gap\_outcome, closest\_work\_ids\[\], search\_scope | E6 → E8 |
| FeasibilityProfile | claim\_id, one rating and rationale per dimension (data, compute, infrastructure, expertise, complexity, experiments), evidence\_ids\[\] | E7 → E8 |
| Report | report\_id, run\_id, sections, citation\_checks\[\], wording\_violations\[\], export\_paths | E8 → API, UI |

EvidenceRecord.evidence\_type is one of CONTRIBUTION, METHOD, DATASET, SETTING, RESULT, LIMITATION, FUTURE\_WORK, GAP\_EXPLICIT or GAP\_IMPLICIT.

### 4.2 IDs

IDs are deterministic, so re-running a step never creates duplicates: a prefix plus the first 16 hex characters of a SHA-256 over a canonical key.

| ID | Prefix | Canonical key |
| --- | --- | --- |
| Paper | P- | Normalized DOI, else arXiv ID, else normalized title and year |
| Document | D- | SHA-256 of the PDF bytes |
| Chunk | C- | document\_id, char\_start, char\_end, chunker\_version |
| Evidence | E- | chunk\_id, evidence\_type, char span, extractor\_version |
| Gap | G- | Sorted member evidence IDs and formation\_version |
| Condition | K- | gap\_id, normalized text, version |
| Run | R- | ULID (time-sortable, not hashed) |

### 4.3 Storage rules

- Raw source text is immutable. Derived records are stored separately and point back to it by ID and offsets.
- Verdict tables are append-only: a re-assessment adds a new row with its rule version and never overwrites.
- The BM25 index, the vectors and any cache are derived and can be rebuilt from Postgres.

## 5. Integration rules

All code is written by Claude Code in one repository and merged only by Shreyas. Teammates contribute data files, never code, so their work cannot break the build.

### 5.1 Ownership

| Path | Owner | Who may change it |
| --- | --- | --- |
| `contracts/`, `docs/DECISIONS.md`, `CLAUDE.md` | Shreyas (Member 1) | Only through a decision entry and a contract version bump |
| `core/`, `engines/`, `adapters/`, `orchestration/`, `api/`, `web/`, `eval/` | Claude Code, reviewed by Shreyas | One phase at a time |
| `data/gold/dev/` | Harshad, Syed, Thanuj, Shreyas | Rows added by their labeler only |
| `data/gold/test/` | Ananya | Kept outside the repo and the laptop until code freeze on 9 Dec |
| `.env` | Shreyas | Never committed |

### 5.2 Rules for Claude Code (copied into `CLAUDE.md`)

1. Read `CLAUDE.md`, `docs/PLAN.md` and `docs/DECISIONS.md` before each phase. Work on one phase only.
2. Order of work: a short plan, tests first, implementation, the full test suite, then a commit tagged `phase-N`.
3. Stop rule: if the same failure survives two fix attempts, stop and write `BLOCKED.md` with the command, the error and what was tried. Never weaken a rule or a test to get past it.
4. No new dependency, contract field or vocabulary value without a `DECISIONS.md` entry. Contract changes bump the schema version.
5. Never fabricate data, metrics, citations or quotes. Mock outputs set `is_mock=true` and are excluded from reports and evaluation.
6. Statuses come only from the deterministic rule modules. LLM and NLI outputs are features.
7. Tests never call the network. External calls sit behind adapters with recorded fixtures.
8. Never open or read `data/gold/test/`. Tune only on `data/gold/dev/`.
9. Treat the gapverify prototype in `reference/` as read-only. Never import from it and never copy its code. Use it only for sample papers and test fixtures, and for the lessons listed in \`docs/DECISIONS.md\`. Rebuild everything from this plan.
10. Windows first: use `pathlib`, document commands for PowerShell, and never use `<placeholders>` in runnable commands.
11. Every run writes its run ID, model IDs, prompt versions and corpus snapshot ID, so any result can be reproduced.
12. Report wording: never "novel", "proven" or "first". "Open gap" appears only next to an OPEN verdict.

### 5.3 Model and data handover

- A model, if any member ever trains one, arrives as a package: checkpoint and SHA-256, model card, a `predict()` function using contract types, evaluation report and split manifest. Claude Code wires it in behind the existing adapter.
- Gold rows arrive as CSV files in the template from section 8. Claude Code validates them with a schema check before use.
- API keys go to Shreyas by private message only, never into the repo, the group chat or a document.

## 6. Evaluation plan

The headline result is a **retrodiction test**: given a gap whose later fate humans already know, does E5 reach the right status at the right as-of date, and how often does it wrongly say CLOSED? The test set stays sealed until code freeze, so no system choice is tuned to it.

### 6.1 Gold sets

| Set | Owner | Size today | Used for |
| --- | --- | --- | --- |
| Dev gap rows | Harshad, Syed (supply chain); Thanuj, Shreyas (NLP) | 30 rows | Building and tuning |
| Dev ideas | Thanuj | 6 ideas | Building E6 |
| Test gap rows | Ananya | 10 rows, 5 per domain | Final numbers only |
| Test ideas | Ananya | 4 ideas, 2 per domain | Final numbers only |

**Rules:** labels come from the literature alone, before anyone sees system output. Quotes are copied exactly. A row with no closing paper found records the minutes searched and the queries tried. On 2 Dec, a second person checks a sample of dev rows and disagreements are settled together.

### 6.2 Protocol

- For a row with a known closing paper published on date tᶜ, run E5 twice: with an as-of date before tᶜ (expected not CLOSED) and after it (expected CLOSED or PARTIALLY\_ADDRESSED). Each row therefore tests the temporal logic as well as the verdict.
- Rows marked OPEN by the labeler are run once, at today's date.
- For each idea, check whether E6 finds the known anticipating paper, or links the idea to the intended gap.

### 6.3 Metrics

| Metric | Definition |
| --- | --- |
| False-closure rate | Wrong CLOSED verdicts ÷ all CLOSED verdicts |
| CLOSED recall | Correct CLOSED ÷ rows labelled CLOSED |
| Coverage | Share of runs not UNDETERMINED |
| Accuracy on decided runs | Correct ÷ runs not UNDETERMINED |
| Closing-paper recall@20 | Known closing paper appears in the top 20 retrieved |
| Quote verification rate | Report quotes that match the source text exactly; must be 100% |
| Anticipation recall | Anticipated ideas for which E6 names the known paper |
| False anticipation | Gap-targeting ideas wrongly marked ANTICIPATED |

### 6.4 Baselines

- **B1 prototype rule:** the gapverify NLI threshold rule on the same retrieved passages.
- **B2 prompted LLM:** the same passages and gap given to an LLM that answers the status directly, with no conditions or rules.
- **B3 retrieval only:** CLOSED if any candidate passage scores above a fixed similarity threshold.

All baselines run on the same corpus snapshot, as-of dates and rows.

### 6.5 Honest limits

With about 40 rows, we report counts, confusion matrices and examples of failures. We make no claim of statistical significance. Most rows have one labeler. The results show feasibility and failure modes, not proof that the method generalizes.

## 7. Schedule

Code freezes on **Wed 9 Dec** and the system is demo-ready on **Mon 14 Dec**, leaving the rest of the demo week as buffer. Each phase starts only when the previous phase's check has passed.

&#91;embedded content: Build schedule · 22 Nov to 14 Dec 2026\]

Phases 1 to 5 run back to back with no slack, so a slipped phase takes time from UI polish first (section 1). The team is needed only on 22 Nov, 2 Dec and 13 Dec.

## 8. Teammate tasks

Each person gives about **2 hours today (22 Nov)**. Nobody writes code or installs anything. Send keys to Shreyas by private message, and send your CSV by end of day. Later asks are optional: 1 hour on 2 Dec to cross-check rows, and 1 hour on 13 Dec for demo rehearsal.

### Harshad (Member 1 co, Member 2)

- [ ] Request a Semantic Scholar API key at semanticscholar.org/product/api. Do this first, because approval can take days.
- [ ] OpenAlex: check docs.openalex.org for whether a free API key is now required. If not, only a contact email is needed. Send whichever applies.
- [ ] Crossref: send the contact email to use for its polite pool. No key is needed.
- [ ] Fill **8 gap rows** for supply chain (AI and ML methods: forecasting, inventory, routing, supplier risk).

### Syed Sameer (Member 3)

- [ ] Create free keys at console.groq.com and cloud.cerebras.ai.
- [ ] Fill **8 gap rows** for supply chain, on different source papers from Harshad's.

### S Thanuj (Member 5)

- [ ] Create free keys at aistudio.google.com and openrouter.ai.
- [ ] Fill **6 gap rows** for retrieval-augmented and efficient language models.
- [ ] Write **6 student-style ideas**, 3 per domain: in each domain, 2 that repeat existing work (name the paper) and 1 that targets a still-open limitation you found while searching (record the source paper in \`notes\`).

### Ananya (evaluation)

- [ ] Fill **10 test gap rows**, 5 per domain, on source papers nobody else used. Coordinate paper choice only by title, never by sharing rows.
- [ ] Write **4 test ideas**, 2 per domain: one anticipated, one gap-targeting.
- [ ] Keep the file private until Shreyas asks for it on 9 Dec. Do not run or view the system before then.

### Shreyas

- [ ] Fill **8 gap rows** for language models.
- [ ] Collect keys into `.env` and run Phase 0 in Claude Code.

### How to fill a gap row (about 12 minutes each)

1. Pick a paper from 2018 to 2023 in your domain with an open PDF (arXiv is easiest).
2. Copy one limitation or future-work sentence **exactly**, with its section name.
3. Search for a later paper that solved it: Google Scholar, "cited by", and keyword search. Spend at most 15 minutes.
4. If found, record its ID, date and one line on what it shows. If not, write NONE\_FOUND and list what you searched.
5. Give your status guess and how sure you are.

Prefer a mix of statuses: some clearly closed, some partly addressed, some still open. A useful row is one you could defend to the teacher.

### File templates

Gap rows, saved as `gaprows_<yourname>.csv`:

```csv
row_id,labeler,domain,source_paper_id,source_year,gap_quote,section,gap_type,closing_paper_id,closing_paper_date,what_closing_paper_shows,status_guess,confidence,search_notes
```

`gap_type` is EXPLICIT or IMPLICIT. `status_guess` is OPEN, PARTIALLY\_ADDRESSED, CLOSED or UNSURE. `confidence` is 1 (low) to 3 (high). Paper IDs are a DOI or an arXiv ID.

Ideas, saved as `ideas_<yourname>.csv`:

```csv
idea_id,labeler,domain,idea_text,idea_type,anticipating_paper_id,target_row_id,notes
```

`idea_type` is ANTICIPATED or GAP\_TARGETING. `idea_text` is 3 to 5 sentences written the way a student would pitch it.

## 9. Claude Code phases

Seven phases, each run in a fresh Claude Code session, each ending with a commit and a check you can see. Before Phase 0, export this doc as Markdown and save it as `docs/PLAN.md` in a new folder `C:\Users\Shreyas\Downloads\gaptrace`.

| Phase | Dates | Builds | Done when |
| --- | --- | --- | --- |
| 0 Foundation | 22 Nov | uv project on Python 3.12, folder layout, `CLAUDE.md`, `DECISIONS.md`, contracts v1.0 with tests, Postgres + pgvector in Docker, prototype copied to `reference/` | Tests pass; Postgres runs with the vector extension; invalid enum values are rejected |
| 1 Core and thin slice | 23–24 Nov | Config, database models and migrations, IDs, provenance, logging, LLM client with cache, NLI, embedding and rerank adapters with mocks, LangGraph skeleton E1 to E8, `gaptrace run` command | A fixture idea runs end to end on mocks and stores every contract; every mock output is flagged |
| 2 Corpus and retrieval (E2) | 25–28 Nov | OpenAlex, Semantic Scholar and Crossref clients; OA PDF fetch; PyMuPDF parsing with sections; chunking; embeddings; BM25; RRF; rerank; citing papers; corpus build script with snapshot ID | Both domain snapshots built; every chunk maps to paper, section, page and offsets; closing-paper recall@20 on dev rows reported |
| 3 Ideas and evidence (E1, E4, E3) | 29 Nov–1 Dec | Idea formalization; role-conditioned extraction with quote verification; descriptive landscape counts | Every stored quote matches its source exactly; a spot-check list is ready for Shreyas |
| 4 Verification (E5) and evaluation harness | 2–5 Dec | Gap formation, t₀, eligibility, conditions (draft, validated, frozen), invalid-at-source check, verification, strength and adequacy, aggregation, residual gaps, retry loop of at most 2 rounds; baselines B1 to B3 | Aggregation truth-table tests pass; the dev metrics table is generated; no CLOSED verdict without every required condition MET |
| 5 Alignment, report and UI (E6, E7, E8) | 6–8 Dec | Claim assessment, feasibility, templated report with linter, FastAPI with SSE, React UI (intake, progress, gaps, evidence drawer, idea assessment, report) | A dev idea runs from the UI; export is blocked by any unverified quote |
| 6 Final evaluation (code frozen) | 9–11 Dec | Test-set runs, bug fixes only, results tables and failure examples | Final numbers reproduce from stored run IDs |

Conditions freeze automatically once the validator's checks pass, with a timestamp. A human review is logged when done. A frozen condition is never edited after retrieval starts; a change creates a new version.

### 9.1 Phase 0 prompt (paste as is)

```text
You are building GapTrace. Read docs/PLAN.md fully before doing anything. It is the source of truth: follow sections 2, 4 and 5 exactly.

Do Phase 0 only: the repository foundation. Do not write any engine logic.

1. Set up a Python 3.12 project in this folder with uv (pyproject.toml). Do not use the system Python 3.14. If uv is missing, install it with its official PowerShell installer.
2. Create the folder layout from section 3 of PLAN.md, with empty packages.
3. Write CLAUDE.md: copy sections 2.1, 2.3 and 5.2 of PLAN.md word for word, then add the PowerShell commands to set up, test and run.
4. Write docs/DECISIONS.md with one entry per decision in section 2 (ID D-001 onward, decision, reason, date 2026-11-22).
5. Implement contracts/ as Pydantic v2 models for every contract in section 4.1, the enums in section 2.3 and the ID functions in section 4.2, with schema_version "1.0". Add tests: valid objects pass, invalid enum values and missing required fields fail, IDs are deterministic.
6. Add docker-compose.yml running the pgvector/pgvector:pg16 image with a named volume and a healthcheck. Add .env.example listing every key named in sections 2.5 and 8 with empty values. Put .env in .gitignore. If Docker is not installed, stop and tell me.
7. Copy C:\Users\Shreyas\Downloads\gapverify2\gapverify into reference/gapverify, excluding .venv, runs, data and caches. Do not import it anywhere.
8. Run the test suite. Start Postgres and confirm the vector extension loads.
9. Run git init, commit, and tag phase-0.

Stop after step 9. Report the files created, the test count and result, and anything blocked. Follow the stop rule in section 5.2.
```

### 9.2 Prompt for every later phase

Change the number to the phase you are running.

```text
Do Phase 1 from the table in section 9 of docs/PLAN.md, and nothing else. First read CLAUDE.md, docs/PLAN.md and docs/DECISIONS.md, then inspect the existing code and give me a short plan before editing. Write the tests first. The phase is done only when its "Done when" condition holds: show me the commands and outputs that prove it. Commit and tag the phase. Follow the stop rule. Stop when done.
```

Review the diff after every phase before starting the next. Look for changed tests, new dependencies, hard-coded labels and any status decided outside the rule modules.

## 10. Risks and open items

The biggest risk is time: seven phases in 20 days. The schedule therefore protects E5 and the evaluation first, and every other part has a cut-down fallback.

| Risk | Effect | Control or fallback |
| --- | --- | --- |
| A phase overruns | Later phases squeezed | Cut in the order in section 1; the slack after 14 Dec is the only buffer |
| Semantic Scholar key arrives late | Slower citation retrieval | Use the shared unauthenticated rate limit with caching until it arrives |
| Supply chain papers are mostly paywalled | Little full text to extract from | Measure the full-text share in Phase 2; narrow to arXiv-heavy subtopics if it is low; abstract-only evidence is flagged and cannot support DEMONSTRATED |
| Free LLM tiers rate-limit | Slow or failed extraction | Cache every call, batch jobs overnight, switch provider through the one client |
| Laptop GPU is an RTX A2000 with 8 GB VRAM | Embedding and NLI speed | Run `nvidia-smi` in Phase 1; 8 GB is enough for bge-base and the NLI model; a small local LLM through Ollama is an optional fallback if free tiers throttle |
| Claude Code usage limits | Phases stall mid-way | Small phases with commits; restart a phase from its last commit |
| Docker not installed or broken | No database | Phase 0 stops and reports; install Docker Desktop before continuing |
| Gold rows are few or uneven | Weak numbers | Report counts and failures honestly; no significance claims |
| Closure conditions stay vague | Many UNDETERMINED verdicts | The validator rejects vague or compound conditions; the rate is reported as a finding, not hidden |

### Open items

- [ ] Run `nvidia-smi` and record the GPU memory (done: 8 GB).
- [ ] Confirm Docker Desktop is installed and running.
- [ ] Confirm the exact demo date in the week of 14 to 20 Dec.

### Deliberately deferred

The following stay in the design for the paper and future work, not in this build: Airflow refresh, Qdrant, GROBID, AWS, a trained citation-relation classifier, fine-tuned models, the full six-dimension E3, the E6 and E7 revision loop, user accounts and DOCX export.
