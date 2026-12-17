# Prompt for Google Antigravity: finish the GapTrace domain-expansion work

Paste everything below the line into the Antigravity agent, with the GAPTRACE repository open as
the workspace (branch `phase-5u-ui`). Run it phase by phase: let the agent finish a phase, read
its report, then say "continue".

---

You are working in the GapTrace repository (Python 3.12, FastAPI, PostgreSQL 16 + pgvector in
Docker, uv, Windows 11 with PowerShell, NVIDIA GPU). Another coding agent did the earlier work;
you continue it. Work carefully, one phase at a time, and stop at each STOP line with a short
report.

## 0. Read first (before any command)

Read these files completely, in this order, and follow them:
1. `CLAUDE.md`. Its rules apply to you too, even though you are not Claude: the methodology
   safeguards, the exact vocabularies, and the "Rules for Claude Code" section.
2. `docs/PLAN.md`, then every `docs/PLAN_ADDENDUM_N.md` (the highest number wins on conflict).
3. `docs/DECISIONS.md`.
4. `docs/HANDOVER_2026-12-17.md`, the state of the work on 17 Dec. Its section 4 lists the
   remaining tasks. This prompt turns them into phases.
5. `docs/DOMAIN_EXPANSION_LOG.md` and `docs/PROPOSAL_SCOPE_GUARDS.md`.

Then summarise in 10 lines what you understood: engines, the 5-domain registry, routing, what
is built, and what is not built. STOP and wait for "continue".

## 1. Hard rules (never break; if a rule blocks you, stop and say so)

1. Never read or open `data/gold/test/`. Never run the held-out evaluation. Tune nothing on gold
   data.
2. Never edit e5-rules-3, its thresholds (0.80 / 0.50), gold files, `reference/`, or anything
   under `gold_ananya/`.
3. Statuses come only from the deterministic rule modules. LLM and NLI outputs are features
   only.
4. Never invent numbers, results, quotes or citations. Every number you write in a doc must be
   copied from a command's output or a file, and you must name that file. If something was not
   run, write "not run".
5. The 3 new domains (D3 healthcare_medical_ai, D4 cybersecurity_ml, D5 iot_edge_smart_energy)
   have no gold rows. Make no accuracy claim about them anywhere. Their label is "UNMEASURED
   DOMAIN: method is general; accuracy measured only on the original 2 domains".
6. Report wording: never "novel", "proven" or "first". "Open gap" only next to an OPEN verdict.
7. Secrets: never print, copy or commit the contents of `.env` or any API key. If you need to
   know whether a key is set, print only "set: yes/no".
8. Idea text goes only to Groq or the local model (the existing `sensitivity="private"`
   routing). Do not add providers, accounts or dependencies. A new dependency, contract field or
   vocabulary value needs a `docs/DECISIONS.md` entry that Shreyas approves, so write a draft
   instead.
9. Data, caches, PDFs, snapshots, `runs/`, `backups/` and `paper/` stay out of git. Check
   `git status` before any commit. Do not commit or push unless I say so in chat.
10. Do not delete or overwrite these snapshots: S-b52ec2bcfe23c873 (nlp), S-cf65e55767dd7a97
    (scm), S-187dd33c98be6621 (breast-cancer topic). Never run `docker compose down -v`. Stop
    only processes you started.
11. Windows: use PowerShell syntax, `pathlib` in code, and no `<placeholders>` in runnable
    commands. If `uv` is not found, run `$env:Path = "C:\Users\Shreyas\.local\bin;$env:Path"`
    first.
12. Tests never call the network. Stop rule: if the same failure survives two fix attempts,
    stop, write `BLOCKED.md` (command, error, what you tried) and report. Never weaken a test or
    a rule to get past a failure.
13. Long commands (builds, real runs: 10 to 60 minutes each) run in the background with their
    output written to a log file. Check the log, not the terminal.

## 2. Phase A: check the environment (about 10 min)

Run and report each result:

```powershell
git status
```

```powershell
git log --oneline -3
```

```powershell
docker compose up -d
```

```powershell
docker ps
```

```powershell
uv run pytest -q
```

Expected:
- the branch is `phase-5u-ui` and the latest commit is the 17 Dec handover;
- the container `gaptrace-db-1` is healthy;
- 571 tests pass and 2 are deselected.

Also report:
- free disk space; stop if under 15 GB;
- whether the database `gaptrace_p2` exists (`docker exec gaptrace-db-1 psql -U gaptrace -Atc "select datname from pg_database"`);
- the snapshot rows: `docker exec gaptrace-db-1 psql -U gaptrace -d gaptrace_p2 -Atc "select snapshot_id, domain from snapshots order by created_at desc"`.

If `gaptrace_p2` is missing, restore it from `backups\gaptrace_p2_2026-12-17.dump`, following
section 2 of the handover file. STOP and report.

## 3. Phase B: resume the three domain builds (1 to 3 hours, mostly waiting)

Run one build at a time, each in the background, with its output written to its log. Do not
start the next one until the previous one has printed its "Snapshot S-..." summary or failed.

```powershell
uv run gaptrace build-domain-snapshot --domain healthcare_medical_ai --snapshot-as-of 2026-12-01 --profile fast *> runs\domain_builds\healthcare_medical_ai.resume.log
```

```powershell
uv run gaptrace build-domain-snapshot --domain cybersecurity_ml --snapshot-as-of 2026-12-01 --profile fast --target-papers 100 *> runs\domain_builds\cybersecurity_ml.resume.log
```

```powershell
uv run gaptrace build-domain-snapshot --domain iot_edge_smart_energy --snapshot-as-of 2026-12-01 --profile fast --target-papers 100 *> runs\domain_builds\iot_edge_smart_energy.resume.log
```

Notes:
- D3 should go almost straight to embedding (its 200 PDFs and parses are stored). D4 resumes
  its PDF fetch.
- A build stopped by its 40-minute fetch budget is marked "partial". That is acceptable; record
  it.
- If a build fails, read the traceback. Fix only a clear bug, with a regression test. Otherwise
  stop and report.

After each build, copy these exactly as printed: papers, with full text, abstract-only, no text,
status, evidence mode, date range, time, the sources line, the abstract-only reasons and the
fetch line. Compute the minutes per stage from the `[HH:MM:SS]` stamps.

Then:

```powershell
uv run python scripts/domain_coverage.py
```

Append a "Phase 2 results" entry to `docs/DOMAIN_EXPANSION_LOG.md`: 5 lines, numbers as printed,
plus what failed. Optionally pin each new snapshot ID under its domain in
`data/snapshots/domains.yaml` (key `snapshot:`), then run `uv run pytest -q tests/unit/test_routing.py`.
STOP and report the table.

## 4. Phase C: start the UI on port 8767 and rerun the breast-cancer idea (about 1 hour)

Start the server in the background (it takes about 30 s before it answers):

```powershell
uv run gaptrace serve --snapshot S-b52ec2bcfe23c873 --port 8767
```

Check that http://127.0.0.1:8767/ loads and that the start form's Options contain a Domain
selector with Auto, D1 to D5 and "Topic snapshot for this idea". Port 8765 may be used by
another old server; leave it alone.

Submit the idea through the API, the same path the UI uses:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8767/api/runs -ContentType "application/json" -Body '{"idea_text":"Early detection of breast cancer using microwave radiometry","as_of":"2026-12-01","snapshot":"S-b52ec2bcfe23c873","mode":"real","domain":"auto"}'
```

Poll `GET /api/runs/<job_id>` every minute until `status` is no longer `running`. When it
finishes, read `runs\<run_id>\summary.json`, `report.md` and `contracts\`, and report:
1. run time; the routed domain and snapshot (`snapshot_routing`); whether D3 now exists, in which
   case it should route to D3;
2. gap status counts, INCOMPLETE gaps and their reasons;
3. whether the report contains "Evaluation basis (dev gold set)" (it should not), the UNMEASURED
   line and the banner;
4. closure conditions that contain a number absent from both the gap quote and the source
   paper;
5. any "study q" text;
6. off-topic gap sentences (for example "sub-Saharan", "Finally, we discuss");
7. whether `GET /api/runs/<job_id>/export/pdf` and `/export/md` return 200 with
   `Content-Disposition: attachment`.

Compare with run R-01MA1FYHJVFXRY2KEGPXSN9GZY (7 of 8 gaps INCOMPLETE from a gzip bug, since
fixed). Do not tune anything. Append 5 lines to the log. STOP.

## 5. Phase D: smoke tests through the UI path (2 to 6 hours, mostly waiting)

With the 8767 server running:

```powershell
uv run python scripts/smoke_domains.py --port 8767
```

It submits 9 ideas one at a time:
- 1 nlp and 1 scm, to check nothing regressed;
- 2 per new domain;
- 1 outside all five (Roman architecture).

It appends each result to `runs/eval_scope/smoke_domains.jsonl`. If it stops, rerunning it
resumes. Do not run anything else heavy at the same time.

Then write a table into `docs/DOMAIN_EXPANSION_LOG.md` exactly as observed, one row per idea:
name, domain chosen and how (`via`), snapshot, stopped early, gap status counts, UNDETERMINED
count, quotes verified/total (evidence and report), INCOMPLETE reasons, anything wrong in the
report, run time.
- Include bad results.
- Do NOT change thresholds, rules or prompts to make results look better.
- If the Roman-architecture idea gets a confident GROUNDED or ANTICIPATED on off-topic quotes,
  record it as a failure.

STOP and report the table.

## 6. Phase E: results doc, test report, backup (about 30 min)

1. Create `docs/RESULTS.md`:
   - **Section "Measured results (original 2 domains)".** Copy the existing E5, baseline and
     retrieval numbers only from `runs/eval/*.json` and `docs/INDEX_FINDING.md`, each with its
     source file and date. Change no number.
   - **Section "Domain coverage".** The table from `scripts/domain_coverage.py`: domain,
     measured yes/no, snapshot, papers, full text, abstract-only, evidence mode, date built.
   - **Section "Smoke tests (unmeasured)".** Point to the Phase D table, with the UNMEASURED
     label.
   - **Section "Limits".** Small N and no significance claims; gold rows partly AI-drafted and
     not human-verified; no CLOSED gold row; closers must be readable on arXiv; the held-out set
     is held out, not blind, and is not run.
2. Create `docs/TEST_REPORT.md` from an actual `uv run pytest -q` run: counts as printed, date,
   the lint result (`uv run ruff check .`) and the mypy result (`uv run mypy`).
3. Back up the database. Do not use PowerShell `>` redirection.

```powershell
docker exec gaptrace-db-1 pg_dump -U gaptrace -d gaptrace_p2 -Fc -f /tmp/gt.dump
```

```powershell
docker cp gaptrace-db-1:/tmp/gt.dump backups\gaptrace_p2_final.dump
```

Report the dump's size. STOP.

## 7. Phase F: drafts that need Shreyas's approval (no code change)

Write `docs/DECISIONS_DRAFT.md` with one draft entry each. Each entry has:
- context;
- the decision;
- why measured numbers are unchanged;
- the tests that cover it.

The entries:
1. the 5-domain registry and its domain labels (a new vocabulary);
2. the `e1_domain/v1` prompt;
3. router-2 and its thresholds (0.6 label confidence; 0.55 similarity, chosen by eye from
   `runs/eval_scope/router_calibration.json`);
4. the idea-mode guards `idea-guards-1` (paper-ID drop, V11 grounding on the idea path, the
   specificity filter, landscape labels, the feasibility relevance filter, quote alias to title);
5. the PDF fetch policy (workers, per-host limit, 45 s cap, circuit breaker) and the per-domain
   build lock;
6. the UI export index `runs/jobs/<job_id>.run` and the no-cache header for UI files.

Also write two proposals. Do not implement them:
- **(a) E6 per-claim candidates in idea mode.** Today E6 reads the run's first 8 COMPETITOR
  papers, so claim CL-cbaeacbc08a309a4 never saw paper P-815fc0b750f76c70 (position 28 of 49).
- **(b) A topic-relevance filter for gap candidates on topic and unmeasured snapshots,** using
  the existing cross-encoder with a threshold set from probe ideas, not gold.

STOP.

## 8. Phase G: E6 numbers for the paper (only if I say "continue G")

The paper in `paper/` has three [TBD] values: `\EsixAntRecall`, `\EsixGapLink` and
`\EsixFalseAnt`. Run:

```powershell
uv run gaptrace eval-e6 --llm real --no-pools
```

It reads the dev gold set only; never `data/gold/test`. If it writes `runs/eval/e6.json`, run
`paper/scripts/build_numbers.py` and report which [TBD] values were filled and their values. If
the command needs a flag or file that does not exist, stop and report; do not invent values.

## 9. Final report format (after the last phase you ran)

Plain and short:
1. Per domain: papers, full text and abstract-only counts, built/partial/failed (from Phase B).
2. What you implemented or fixed, with the test for each; what you skipped and why.
3. The smoke-test table.
4. Known weaknesses you saw, stated plainly.
5. `git status`: the files changed, and confirmation that no data, `.env` or `paper/` is staged.
   Do not commit; I will decide.
6. The viva line, only if Phase B built all three:
   "The method is general; we built corpora for 5 domains and measured accuracy on 2."
   Otherwise: "built corpora for N domains", with the true N.
