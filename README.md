# GapTrace

GapTrace checks research gaps that authors state in their papers. It finds whether later
work has addressed each gap, as of a given date, and assesses a new idea against the
verified gaps and the prior work. Every conclusion cites a stored, verified quote.
Statuses come only from deterministic, versioned rules; LLM and NLI outputs are features.

The plan is in [docs/PLAN.md](docs/PLAN.md), with its addenda (`docs/PLAN_ADDENDUM_N.md`;
the highest number wins on a conflict). The decisions are in
[docs/DECISIONS.md](docs/DECISIONS.md), and the rules for Claude Code are in
[CLAUDE.md](CLAUDE.md), which also lists every command.

## Status

Markers: **[implemented]** means it is built and tested in this repository.
**[planned]** means it is in the plan but not built yet. **[deferred]** means it is future
work by plan section 1.

| Part | Status | Notes |
| --- | --- | --- |
| Contracts v1.0, IDs, provenance, Postgres + pgvector, migrations | [implemented] | Phases 0-1 |
| LangGraph workflow E1 to E8, `gaptrace run`, mock mode | [implemented] | Phase 1 |
| E2 corpus and retrieval: OpenAlex, Semantic Scholar, arXiv, OA PDFs, chunks, hybrid search, rerank, snapshots | [implemented] | Phase 2 |
| E1 idea formalization, E4 role-based evidence with verified quotes, E3 landscape counts | [implemented] | Phase 3 |
| Available dates, gap formation, frozen closure conditions, closure pools | [implemented] | Phase 4A |
| E5 verification rules (`e5-rules-3`), `verify-gap`, `eval-e5` with baselines B1-B3 | [implemented] | Phases 4B, 4C |
| Shared cached gap pools between the workflow and `verify-gap`; `prebuild-pools` | [implemented] | Phase 4C (Addendum 6 0.5) |
| Groq key rotation; private calls only to Groq or a local Ollama model (off by default) | [implemented] | Addendum 6 0.6, B6 |
| E6 alignment: anticipation, gap alignment, gap outcome (`e6-rules-1`, then `e6-rules-2`) | [implemented] | Phase 5 |
| E7 feasibility: FACT / CONCLUSION / HYPOTHESIS items, measured hardware, no composite score (`e7-rules-1`) | [implemented] | Phase 5 |
| E8 templated report, citation and wording checks, Markdown and PDF export | [implemented] | Phase 5 |
| FastAPI backend, background jobs with heartbeat and timeout, local web UI (plain HTML and JS) | [implemented] | Phase 5 (D-161, D-162) |
| `prebuild` and offline replay for the demo | [implemented] | Phase 5 |
| One GPU user at a time across processes (`.cache/gpu.lock`) | [implemented] | Phase 5 (D-182) |
| E6 NLI gate, private second opinion and caption cap (`e6-rules-2`) | [implemented] | Phase 5 (D-183); proposal in `docs/PROPOSAL_E6_RULES_2.md` |
| `eval-e6` on the dev ideas | [implemented] | Phase 5 |
| E6 per-claim candidates | [planned] | Known limitation: every claim reads the first 8 COMPETITOR papers (claim 1's search). It did not cost recall on dev (known papers found 4/4). Not applied; see `docs/PROPOSAL_E6_CANDIDATES.md` |
| E6 contestedness | [planned] | Not built in Phase 5 |
| React UI and SSE progress | [planned] | Replaced for now by a plain page that polls (D-162) |
| Final evaluation on the sealed test set | [planned] | Phase 6 |
| Airflow refresh, Qdrant, GROBID, AWS, user accounts, DOCX export, the E6/E7 revision loop | [deferred] | Plan section 1 |

## Set up (Windows, PowerShell)

Run these from the repository root. If `uv` is not on `PATH`, add it for the session:

```powershell
$env:Path = "C:\Users\Shreyas\.local\bin;$env:Path"
```

```powershell
uv sync --extra ml
```

```powershell
Copy-Item .env.example .env
```

```powershell
docker compose up -d
```

```powershell
uv run alembic upgrade head
```

```powershell
uv run pytest -q
```

## Demo steps

The demo idea is the dev idea TH-I06 on the nlp snapshot `S-b52ec2bcfe23c873`. The first
step needs the network and the LLM keys in `.env`. Later steps replay from the cache with
no network.

1. Cache everything for the idea. This runs one real run, then an offline replay that must
   give the same verdicts:

   ```powershell
   uv run gaptrace prebuild --idea-id TH-I06 --as-of 2026-12-01 --snapshot S-b52ec2bcfe23c873
   ```

2. Replay it from the command line with no network:

   ```powershell
   uv run gaptrace run --idea-id TH-I06 --as-of 2026-12-01 --snapshot S-b52ec2bcfe23c873 --llm real --offline
   ```

3. Start the local UI. It runs on this laptop only, at http://127.0.0.1:8765/:

   ```powershell
   uv run gaptrace serve --snapshot S-b52ec2bcfe23c873
   ```

4. In the page:
   - choose the idea TH-I06, the as-of date 2026-12-01 and the mode `offline`, then start
     the run;
   - follow the steps and the heartbeat;
   - open the report;
   - download the Markdown or PDF export. Export is refused, with its reasons, if any
     record is a stub or a mock, or if any quote is unverified.

Each run writes `runs/RUN_ID/` with:

- `summary.json`, which holds the run ID, model IDs, prompt versions, the snapshot and the
  call counts;
- the contract records;
- `details.json`;
- `report.md` and `report.pdf`, when export is allowed.

## Back up the demo cache

The offline demo needs four things. Sizes were measured on 2026-11-29.

| What | Where | Size | Why |
| --- | --- | --- | --- |
| Postgres database `gaptrace_p2` | Docker volume `gaptrace_gaptrace_pgdata` | about 0.7 GB | Papers, chunks, gap pools, frozen conditions, verdicts and runs |
| LLM answer cache | `.cache/llm/` | about 2 MB | Every cached answer; the offline replay reads only this |
| HTTP cache | `.cache/http/` | about 0.5 GB | Fetched metadata and PDFs; needed only to rebuild pools |
| Model weights | `%USERPROFILE%\.cache\huggingface\` | about 1.1 GB | Embedder, reranker and NLI cross-encoder, loaded with no network |

Also keep `data/snapshots/` (BM25 indexes, small) and `.env` (keys and model pins; store it
privately). `runs/` holds the run folders and reports; it is optional for the replay.

Dump the database to a file with the container running. The dump is written inside the
container and then copied out, because a PowerShell `>` redirect would re-encode the binary
dump:

```powershell
docker exec gaptrace-db-1 sh -c 'pg_dump -U "$POSTGRES_USER" -Fc -f /tmp/gaptrace_p2.dump gaptrace_p2'
```

```powershell
docker cp gaptrace-db-1:/tmp/gaptrace_p2.dump gaptrace_p2.dump
```

## Privacy

Calls whose prompt carries the idea text are private. They go only to Groq or, when
`GAPTRACE_OLLAMA_ENABLED` is true, to a local Ollama model. They never go to Google AI
Studio or OpenRouter. Keys are never logged or shown; job views and errors redact them.
