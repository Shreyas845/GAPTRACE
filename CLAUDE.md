# CLAUDE.md

Rules for Claude Code working in this repository. The sections below are copied
word for word from `docs/PLAN.md` (sections 2.1, 2.3 and 5.2) because they are
frozen agreements: changing any of them needs a new entry in `docs/DECISIONS.md`
approved by Shreyas.

## Working rules

1. Before each phase, read docs/PLAN.md and every docs/PLAN_ADDENDUM_N.md. The highest-numbered addendum wins on any conflict.

## 2.1 Methodology safeguards (non-negotiable)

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

## 2.3 Vocabularies (exact spellings)

| Field | Values |
| --- | --- |
| Gap status | OPEN, PARTIALLY_ADDRESSED, CLOSED, UNDETERMINED, plus a separate `invalid_at_source` flag. NOT_YET_VERIFIED is a UI label only, not a verdict. |
| Condition state | UNMET, PARTLY_MET, MET, UNDETERMINED |
| Condition review | DRAFT, VALIDATED, REJECTED, FROZEN |
| Evidence strength | DEMONSTRATED, CLAIMED, PROPOSED |
| Evidence adequacy | STRONG, MODERATE, WEAK, INSUFFICIENT |
| Anticipation | ANTICIPATED, PARTIALLY_ANTICIPATED, NONE_FOUND_IN_SCOPE |
| Gap alignment | DIRECT, ENABLING, NONE_FOUND |
| Gap outcome | GROUNDED, TARGETS_ADDRESSED_PROBLEM, UNANCHORED |
| Paper role | COMPETITOR, GAP_SOURCE, CLOSURE_CANDIDATE |
| Citation relation (feature only) | SUPPORT, EXTEND, QUALIFY, REFUTE, BACKGROUND |

The terms Resolved, Still Open and Uncertain are retired everywhere, including in the prototype.

## 5.2 Rules for Claude Code

1. Read `CLAUDE.md`, `docs/PLAN.md` and `docs/DECISIONS.md` before each phase. Work on one phase only.
2. Order of work: a short plan, tests first, implementation, the full test suite, then a commit tagged `phase-N`.
3. Stop rule: if the same failure survives two fix attempts, stop and write `BLOCKED.md` with the command, the error and what was tried. Never weaken a rule or a test to get past it.
4. No new dependency, contract field or vocabulary value without a `DECISIONS.md` entry. Contract changes bump the schema version.
5. Never fabricate data, metrics, citations or quotes. Mock outputs set `is_mock=true` and are excluded from reports and evaluation.
6. Statuses come only from the deterministic rule modules. LLM and NLI outputs are features.
7. Tests never call the network. External calls sit behind adapters with recorded fixtures.
8. Never open or read `data/gold/test/`. Tune only on `data/gold/dev/`.
9. Treat the gapverify prototype in `reference/` as read-only. Never import from it and never copy its code. Use it only for sample papers and test fixtures, and for the lessons listed in `docs/DECISIONS.md`. Rebuild everything from this plan.
10. Windows first: use `pathlib`, document commands for PowerShell, and never use `<placeholders>` in runnable commands.
11. Every run writes its run ID, model IDs, prompt versions and corpus snapshot ID, so any result can be reproduced.
12. Report wording: never "novel", "proven" or "first". "Open gap" appears only next to an OPEN verdict.

## PowerShell commands

Run from the repository root (`C:\Users\Shreyas\Documents\GAPTRACE`). All commands
assume `uv` is on `PATH`; if it is not, add it for the current session first:

```powershell
$env:Path = "C:\Users\Shreyas\.local\bin;$env:Path"
```

### Set up

The `ml` extra installs PyTorch (CUDA 12.8 wheels) and sentence-transformers for the GPU:

```powershell
uv sync --extra ml
```

```powershell
Copy-Item .env.example .env
```

### Database (Postgres + pgvector)

```powershell
docker compose up -d
```

```powershell
uv run alembic upgrade head
```

```powershell
docker compose down
```

### Test

Tests marked `db` need the container running (`docker compose up -d`); they create and
migrate their own `gaptrace_test` database. Without it they are skipped, with a reason.

```powershell
uv run pytest -q
```

Opt-in tests that use the real APIs or the GPU (excluded by default):

```powershell
uv run pytest -q -m live
```

```powershell
uv run pytest -q -m gpu
```

```powershell
uv run ruff check .
```

```powershell
uv run mypy
```

### Run

Phase 1 runs the whole workflow on mocks and writes `runs/<run_id>/`:

```powershell
uv run gaptrace run --idea-file tests/fixtures/idea_rag.txt --as-of 2026-12-01 --profile fast
```

Add `--no-db` to skip storing records in Postgres, or `--snapshot` with a snapshot ID to
retrieve from a built corpus. To list a provider's model IDs for pinning in `.env`:

```powershell
uv run gaptrace list-models --provider groq
```

### Corpus and retrieval (Phase 2)

```powershell
uv run gaptrace smoke-scholarly
```

```powershell
uv run gaptrace gpu-check --chunks 1000 --domain nlp
```

```powershell
uv run gaptrace build-corpus --domain nlp --snapshot-as-of 2026-12-01 --profile fast --limit 60
```

```powershell
uv run gaptrace search --domain nlp --query "retrieval-augmented generation" --top 10
```

```powershell
uv run gaptrace verify-offsets --domain nlp --sample 20
```

```powershell
uv run gaptrace eval-retrieval
```

### LLM, E1/E4 and evaluation (Phase 3)

Models are pinned in `.env` (`GAPTRACE_<PROVIDER>_MODEL`). Every LLM command takes `--max-calls`
(default: the profile's `max_llm_calls`, 400 on fast) and writes to `.cache/llm/usage.jsonl`.

```powershell
uv run gaptrace smoke-llm
```

```powershell
uv run gaptrace llm-usage
```

```powershell
uv run gaptrace citing --paper arXiv:2106.09685 --domain nlp --source openalex --refresh
```

```powershell
uv run gaptrace backfill-citations --snapshot S-e14238c228f2ad55
```

```powershell
uv run gaptrace landscape --snapshot S-cf65e55767dd7a97
```

```powershell
uv run gaptrace eval-e4 --llm real
```

```powershell
uv run gaptrace eval-e1 --llm real
```

A run with the real LLM needs a snapshot; it verifies each gap on its cached gap pool and writes
`report.md` and `report.pdf` to the run folder when every export check passes:

```powershell
uv run gaptrace run --idea-file tests/fixtures/idea_rag.txt --as-of 2026-12-01 --snapshot S-e14238c228f2ad55 --llm real
```

```powershell
uv run gaptrace run --idea-id TH-I01 --as-of 2026-12-01 --snapshot S-cf65e55767dd7a97 --llm real
```

### Dates, conditions and closure pools (Phase 4A)

Resolve available dates (arXiv v1 vs provider dates) for a snapshot's papers:

```powershell
uv run gaptrace resolve-dates --domain nlp
```

Form each dev row's gap from its quote and freeze its closure conditions (writes
`runs/<run_id>/conditions_review.md`; no gap status is assigned):

```powershell
uv run gaptrace conditions --all-rows --llm real
```

Build one gap's closure pool (conditions are frozen first if needed):

```powershell
uv run gaptrace build-gap-pool --gap-row TH-G02 --as-of 2023-06-22
```

Check whether each dev row's closing paper is in its pool (gold is read only here; `--build`
builds missing pools at closing date + 30 days):

```powershell
uv run gaptrace eval-pool --build
```

Score stored pools of an earlier pool version (row=pool ID), for example the `pool-1` pools:

```powershell
uv run gaptrace eval-pool --pool TH-G02=GP-92bbd5f61e3155e5 --pool TH-G06=GP-e367c2741dec6484
```

### Verification (E5) and its evaluation (Phase 4B)

Counts of the dev gold set (rows, skipped placeholders, UNSURE, confidence 1, AI_DRAFTED,
HUMAN_VERIFIED):

```powershell
uv run gaptrace gold-check
```

Run E5 for one dev gap at one date (the verdict and its evidence are appended, never
overwritten; `--max-calls` is the LLM budget, default 600):

```powershell
uv run gaptrace verify-gap --gap-row TH-G06 --as-of 2024-05-25 --llm real --max-calls 600
```

Print the stored verdicts of a dev gap with their quotes and offsets:

```powershell
uv run gaptrace show-verdict --gap-row TH-G06 --as-of 2024-05-25
```

Evaluate E5 before and after each closing paper, with baselines B1-B3, ablations and call
counts (gold is read only here; stored verdicts are reused, so the command resumes):

```powershell
uv run gaptrace eval-e5 --llm real --max-calls 600
```

### Alignment, feasibility, report, API and demo (Phase 5)

Build and cache the gap pools a run of an idea needs (E1 to E5 forming, then each pool):

```powershell
uv run gaptrace prebuild-pools --idea-id TH-I06 --as-of 2026-12-01 --snapshot S-b52ec2bcfe23c873
```

Cache everything for a demo (one real run, then an offline replay that must reproduce it):

```powershell
uv run gaptrace prebuild --idea-id TH-I06 --as-of 2026-12-01 --snapshot S-b52ec2bcfe23c873
```

Replay a prebuilt idea with no network (LLM cache and stored pools only):

```powershell
uv run gaptrace run --idea-id TH-I06 --as-of 2026-12-01 --snapshot S-b52ec2bcfe23c873 --llm real --offline
```

Start the local API and web UI at http://127.0.0.1:8765/ (laptop only):

```powershell
uv run gaptrace serve --snapshot S-b52ec2bcfe23c873
```

Evaluate E6 on the dev ideas that name an anticipating paper or a target gap row (gold is
read only here):

```powershell
uv run gaptrace eval-e6 --llm real --no-pools --reuse TH-I06=R-01M8HTYAQNP9PV9YT6MM5QBASB
```

Each idea uses its domain's latest snapshot unless `--snapshot` names one. `--no-pools` skips
closure-pool building (the E6 metrics do not use gap statuses), and `--reuse IDEA=RUN_ID`
scores an earlier run folder. GPU calls from every process take turns on `.cache/gpu.lock`
(D-182).

Closure-pool passages use exact (filter-first) vector search by default (D-188). To use the
pre-D-188 approximate query for the current session (stored rankings and eval-e5 verdict reuse
are kept apart per mode):

```powershell
$env:GAPTRACE_POOL_SEARCH = "ann"
```

Compare two eval-e5 runs from their stored verdict details (writes
`runs/eval/e5_before_after.json`):

```powershell
uv run python scripts/e5_before_after.py R-01M8HQ0P08D1CX76DH2NS7YMDF R-01M98MPQEG8ZDKGRY9P2H098D7,R-01M98RQC2XWSYFH8X5SRNCQWW8
```

A local Ollama model can serve private calls (idea text) after Groq; it is off by default.
To turn it on for the current session:

```powershell
$env:GAPTRACE_OLLAMA_ENABLED = "true"
```

