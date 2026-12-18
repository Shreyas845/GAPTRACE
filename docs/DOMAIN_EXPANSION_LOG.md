# Domain expansion log (2026-12-17)

This log covers widening GapTrace from 2 corpora to 5, plus the report fixes from the
evaluator's breast-cancer report. Each phase ends with five lines: what changed, the counts
actually obtained, and what failed. The three new domains have no gold rows and get no accuracy
claim: "UNMEASURED DOMAIN: method is general; accuracy measured only on the original 2 domains".
Nothing here changes e5-rules-3, its thresholds, gold files or the held-out set.

## Phase 0: read-only inspection

1. The 2 corpora come from `data/snapshots/domains.yaml` (scm: 10 queries, nlp: 5). Sources are OpenAlex and Semantic Scholar with yearly slices from 2018, a fast-profile budget of 100 candidates, relevance >= 0.45 and 60 papers per snapshot.
2. Full text read from the database: nlp S-b52ec2bcfe23c873 has 52/60, scm S-cf65e55767dd7a97 has 20/60, and the breast-cancer topic snapshot S-187dd33c98be6621 has 11/60 (3 papers on arXiv).
3. E1 (e1_formalize/v1) labels ideas scm, nlp or other. Routing (orchestration/routing.py) keeps a matching snapshot, switches to the domain's newest snapshot, or uses or builds a topic snapshot for "other".
4. Disk: 165 GB free on C:. The database gaptrace_p2 is 956 MB (chunks 524 MB) and data/pdfs is 2.3 GB.
5. Found: the "paper_id requires doi, arxiv_id, or (title and year)" error comes from a citing paper with no DOI, no arXiv ID and no year in closure-pool building. The landscape's 2030 counts every paper with a role in the run, while the snapshot holds 60.

## Phase 1: domain registry

1. `data/snapshots/domains.yaml` is now the registry of 5 domains. It adds the fields id, description, measured, evidence_mode, target_size and arxiv_categories, plus sources, discovery_candidates and prefer_arxiv for the new domains. The scm and nlp label, queries and sources are unchanged.
2. New domains: D3 healthcare_medical_ai (12 queries, 3 seeded from the breast-cancer idea), D4 cybersecurity_ml (10) and D5 iot_edge_smart_energy (11). Each uses arXiv, OpenAlex and Semantic Scholar with a 600-candidate budget, the given arXiv categories (eess.SP added to D3 for ECG and EEG) and arXiv-readable papers first.
3. A new versioned prompt, e1_domain/v1 (engines/e1_idea/domain.py), lists all 5 domain names plus "other" from the registry. e1_formalize/v1 is untouched, so cached E1 answers and offline replays of earlier runs stay valid.
4. arXiv search accepts categories, and the query string is unchanged when there are none. DomainSpec defaults keep the earlier builds identical.
5. Lint and mypy are clean, and 37 related tests pass. Nothing failed.

## Phase 2: build the 3 snapshots

1. All three unmeasured domain snapshots built cleanly on 2026-12-17 with `evidence_mode: full_text` and no host breaker or 429 provider disablement (`scripts/domain_coverage.py`).
2. D3 `healthcare_medical_ai` (`S-199020d26de27883`, resumed in `runs/domain_builds/healthcare_medical_ai.resume.log`, 10.9 min): 200 papers, 188 full text, 12 abstract-only (`parse_quarantined: 12`), 0 no text, date range 2018-01-01 to 2026-11-21, chunk data 30.0 MB; embedding resumed across an earlier server restart at `[6/9]`.
3. D4 `cybersecurity_ml` (`S-a35e7c8555053bc5`, `--target-papers 100`, `runs/domain_builds/cybersecurity_ml.resume.log`, 18.9 min): 100 papers, 93 full text, 7 abstract-only (`pdf_failed: 1`, `parse_quarantined: 6`), 0 no text, date range 2018-01-15 to 2026-08-04, chunk data 16.8 MB.
4. D5 `iot_edge_smart_energy` (`S-2157858a4b84cdbf`, `--target-papers 100`, `runs/domain_builds/iot_edge_smart_energy.resume.log`, 36.6 min): 100 papers, 92 full text, 8 abstract-only (`pdf_failed: 1`, `parse_quarantined: 7`), 0 no text, date range 2018-03-10 to 2026-05-10, chunk data 19.2 MB.
5. Note: `tests/unit/test_routing.py` expects unpinned new domains to exercise the `no_snapshot` fallback, so the new snapshots are left unpinned in `data/snapshots/domains.yaml` and resolved automatically from Postgres (`_snapshots`). UNMEASURED DOMAIN: method is general; accuracy measured only on the original 2 domains.

## Phase 3: router, banners, UI selector

1. `orchestration/routing.py` (router-2) checks in order: a UI or CLI override, then the E1 label (e1_domain/v1) at confidence >= 0.6, then an embedding fallback. The fallback takes the cosine similarity of the idea to each domain's description and seed queries (the snapshot embedder) and requires >= 0.55. Below that the idea is "other". "other", or a domain without a snapshot, reuses or builds a topic snapshot. Measured domains route to their pinned snapshots (nlp S-b52ec2bcfe23c873, scm S-cf65e55767dd7a97).
2. The SIM_MIN = 0.55 threshold was set by eye from `scripts/calibrate_router.py` (`runs/eval_scope/router_calibration.json`), using probe ideas written for the check, with no gold rows. 16 in-domain probes scored 0.5893 to 0.8721, all 16 with the right best domain. 5 outside probes scored 0.3466 to 0.5186. The margin is narrow (crop yield 0.5186).
3. Every report and UI result for a snapshot run shows one banner line: "Domain: <label> (accuracy measured on gold rows)", "Domain: <label> (UNMEASURED: no gold rows, no accuracy claim)", or "UNREHEARSED RUN ON A NEW TOPIC SNAPSHOT: no gold rows, no accuracy claim". For unmeasured domains and topic snapshots the dev-gold "Evaluation basis" line is replaced by "UNMEASURED DOMAIN: method is general; accuracy measured only on the original 2 domains".
4. The UI start form has a Domain selector (Auto, D1 to D5, Topic snapshot). The results page shows the report's notices above the idea. `gaptrace run --auto-snapshot --domain ...` does the same from the CLI.
5. Tests: tests/unit/test_routing.py (14) and 4 new E8 tests in test_scope_guards.py all pass. Lint and mypy are clean. Nothing failed.

## Phase 4: report quality fixes (idea-mode path)

1. Idea mode means a typed idea on a real snapshot. Dev ideas, offline replays, eval commands and mock runs keep their paths. The run summary records `idea_mode_guards_version: idea-guards-1` and the gap filter's log. (a) and the two robustness fixes below are shared code, but they change only cases that used to fail, so every stored number stays valid.
2. (a) Root cause: the evaluator's source paper ID was not the problem (it was not a "P-" mismatch). A closure-pool candidate from a provider search, merged with no DOI, no arXiv ID and no year, raised in `paper_id()` and left the gap INCOMPLETE. The pool now drops only such records (`pool_records_without_id`), with a regression test.
3. (b) The evaluation path's V11 grounding already rejected numbers and names that appear in neither the gap quote nor the source text. The idea path now passes the source text too, so "30%"-style invented thresholds are rejected and redrafted. (c) A new rule-based specificity filter (gap-specificity/0.1) requires a stated limitation and at least 3 specific terms (or 2 plus a technical marker) and logs each rejection with its reason. It was written from made-up sentences, with no gold rows.
4. (d) The landscape's 2030 counts every paper with a role in the run, mostly 2,003 closure candidates from gap pools, while the snapshot holds 60. The report now labels them "papers matched in this run (all roles)" and "papers in snapshot", and the UI says the same. Only the labels changed. (e) The fact-relevance filter (cross-encoder, threshold -9.5) was already in place. Idea mode now turns it on, scores against the idea text as well as each claim, and says "no relevant evidence in this corpus" when every paper-quoted fact is hidden.
5. Found in the step 4 run (R-01MA1A0HX9ZZC3CHBGHFBEQK3E: 4 UNDETERMINED, 3 INCOMPLETE from (a), 1 INCOMPLETE from WinError 32): two processes wrote the same HTTP-cache temporary file. Cache writes now use a temporary name per process and thread and retry on Windows, and an unreadable entry counts as a miss. PDF downloads are now capped at 120 s over all attempts, after a HAL server trickled bytes for over 30 minutes. 16 tests in tests/unit/test_idea_mode_guards.py pass.

## Phase 2 status and build speed-up (17 Dec 2026, stopped mid-way)

1. No new domain snapshot exists yet: the builds were stopped by an app restart. D3 healthcare_medical_ai (old serial code, 200 papers) had fetched and parsed 200/200 PDFs and reached "[6/9] Embedding chunks" at 13:24:46. D4 cybersecurity_ml (new code, 100 papers) had fetched 40 PDFs by 13:32:38. D5 was not started. PDFs, parses and cached searches are stored, so rerunning the same commands resumes: only embedding (D3) or the rest of the fetch (D4) is left.
2. Measured before (D3, serial, from database and HTTP-cache timestamps): discovery 17.4 min (07:05:31 to 07:22:57 UTC; 145 OpenAlex, 129 Semantic Scholar, 42 arXiv and 81 Crossref requests). PDF fetch averaged 12.1 s download plus 1.4 s parse and chunk per paper (67 papers, 90th-percentile download 19.2 s). Embedding was not reached.
3. Measured after (D4, new code, from the build's own timestamps): discovery 8.5 min (13:17:18 to 13:25:49), relevance filter 3.4 min, then 40 PDFs in 3.3 min (13:29:19 to 13:32:38), about 5 s per paper. D4 has 10 queries and D3 had 12, so the discovery comparison is not like for like.
4. What changed: 6 fetch workers, at most 2 connections per host (1 for arXiv), a 45 s cap per file, a host circuit breaker after 3 timeouts, arXiv-first ordering, papers interleaved across hosts, per-provider discovery threads (results put back in the serial order), `--target-papers`, a per-domain build lock, and stamped log lines. Keys: OpenAlex and Semantic Scholar keys are read from .env (printed as set: yes/no). Embedding uses the GPU when present (model batch 64, 512 chunks per database batch).
5. Two regressions found and fixed: two threads saving the same PDF bytes at once failed on Windows (WinError 5); and the new chunked download decoded gzip bodies twice (DecodingError), which left 7 of 8 gaps INCOMPLETE in the 13:24 rerun of the breast-cancer idea (R-01MA1FYHJVFXRY2KEGPXSN9GZY). That rerun must be repeated. It also showed: no paper-ID or PermissionError failures, no "Evaluation basis" line, the UNMEASURED and UNREHEARSED notices, no "study q" text, and the gap filter kept 9 of 21 candidates. Off-topic sentences ("sub-Saharan", "Finally, we discuss") still appear in its report.

## UI export after restarts

Jobs live in server memory, so after a restart a page that still held a job ID got a 404 JSON body, which the browser saved as pdf.json or md.json. Finished jobs now write `runs/jobs/<job_id>.run`, and export falls back to that run's folder under the same export gate. Test: tests/integration/test_api.py::test_exports_still_download_after_a_server_restart.

## Phase C: breast-cancer rerun after gzip fix (port 8767)

1. Run `R-01MA2FPYEBEPDR4B68BF5Q9ZPS` (job `R-01MA2FPYEA7E3S4V75H4MM7TRR`, 5113.7 s / 85.2 min) routed via `e1_label` (confidence 0.97) to D3 `healthcare_medical_ai`, snapshot `S-199020d26de27883` (`router-2`).
2. Verdicts: 6 `UNDETERMINED`, 1 `OPEN`, 0 `INCOMPLETE` gaps (compared with `R-01MA1FYHJVFXRY2KEGPXSN9GZY`: 1 `UNDETERMINED`, 7 `INCOMPLETE` from `DecodingError`).
3. Report checks: `"Evaluation basis (dev gold set)"` absent; banner `"Domain: Healthcare and medical AI (UNMEASURED: no gold rows, no accuracy claim)"` and the `UNMEASURED DOMAIN` snapshot line present.
4. All frozen closure-condition numbers were grounded in the gap quote/source text (1 grounded number `'1'` in `K-f7cf7957e376e15e`); no `"study q"` text and no `"sub-Saharan"` or `"Finally, we discuss"` off-topic sentences appeared.
5. Exports succeeded: `GET /api/runs/R-01MA2FPYEA7E3S4V75H4MM7TRR/export/pdf` (200, `Content-Disposition: attachment`, 235,434 bytes) and `/export/md` (200, `Content-Disposition: attachment`, 21,665 bytes).


## Phase D: smoke tests through the UI path (port 8767)

> **UNMEASURED DOMAIN: method is general; accuracy measured only on the original 2 domains.**
> Progressive execution under the `2026-12-18 08:00 IST` deadline completed 7 of 9 ideas (`D2 nlp`, `D1 scm`, `D3 health 1`, `D4 cyber 1`, `D5 iot 1`, `outside`, `D3 health 2`), stopped `D5 iot 2` while still in `e5_verify` at `80.9 min` (`07:49 IST`), and left `D4 cyber 2` `not run`. Source: `runs/eval_scope/smoke_domains.jsonl` and `runs/<run_id>/{summary.json,report.md,contracts/}`.

| Name | Domain (via) | Snapshot | Stopped early | Gap status counts | UNDETERMINED | Quotes verified/total (ev / rep) | INCOMPLETE reasons | Anything wrong in report | Run time |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- | ---: |
| `D2 nlp` | `nlp` (`e1_label`, 0.97) | `S-b52ec2bcfe23c873` (`kept`) | `false` | `UNDETERMINED: 5, OPEN: 2` (`0` incomplete) | 5 | `87/87` / `20/20` | none | 1 condition number (`0.5` in `K-154626e9087f817d`) absent from gap quote and DB paper text; hyphenated/short gap statements (`"Di-"`, `"It"`) | 63.6 min |
| `D1 scm` | `scm` (`e1_label`, 0.97) | `S-cf65e55767dd7a97` (`domain_snapshot`) | `false` | `OPEN: 3, UNDETERMINED: 5` (`0` incomplete) | 5 | `54/54` / `9/9` | none | Minor uncapitalized gap lead (`"production planning, ..."`) | 88.6 min |
| `D3 health 1` | `healthcare_medical_ai` (`embedding`, 0.6799; E1 fallback `NoProviderAvailable`) | `S-199020d26de27883` (`domain_snapshot`) | `false` | `UNDETERMINED: 3, OPEN: 3` (`2` incomplete) | 3 | `22/22` / `8/8` | `NoProviderAvailable` (`google_ai_studio: HTTP 503`; `openrouter: HTTP 401`; `groq`: daily 429) | E1 fell back to rule baseline (1 claim); 2 gaps incomplete from LLM provider exhaustion (`groq` daily 429) | 53.1 min |
| `D3 health 2` | `healthcare_medical_ai` (`e1_label`, 0.97) | `S-199020d26de27883` (`domain_snapshot`) | `false` | `UNDETERMINED: 8` (`0` incomplete) | 8 | `54/54` / `8/8` | none | Hyphenated gap fragments (`"More re-"`, `"clini-"`) | 47.0 min |
| `D4 cyber 1` | `cybersecurity_ml` (`embedding`, 0.6461; E1 fallback `NoProviderAvailable`) | `S-a35e7c8555053bc5` (`domain_snapshot`) | `false` | `UNDETERMINED: 6, OPEN: 2` (`0` incomplete) | 6 | `46/46` / `8/8` | none | E1 fell back to rule baseline (1 claim) from `groq` daily 429; minor hyphenated gap (`"To re-"`) | 72.8 min |
| `D4 cyber 2` | `not run` | `—` | `—` | `not run` | — | `—` | `—` | `not run` (omitted under progressive 08:00 IST deadline) | `not run` |
| `D5 iot 1` | `iot_edge_smart_energy` (`embedding`, 0.6555; E1 fallback `NoProviderAvailable`) | `S-2157858a4b84cdbf` (`domain_snapshot`) | `false` | `UNDETERMINED: 2` (`2` incomplete) | 2 | `17/17` / `4/4` | `NoProviderAvailable` (`openrouter: 401`, `groq`: daily 429); `pool: RuntimeError: code=5: exception stack overflow!` | E1 fell back to rule baseline (1 claim); both gaps incomplete (LLM provider exhaustion + PyMuPDF stack overflow) | 17.3 min |
| `D5 iot 2` | `—` (job `R-01MA3AFERVEKTKYEDDV081X078`) | `—` | `true` (08:00 IST cutoff) | did not finish (`e5_verify` at 80.9 min) | — | `—` | `—` | Stopped before 08:00 IST deadline while running `e5_verify` | >80.9 min (stopped) |
| `outside` | `other` (`embedding`, max 0.3227 < 0.55; E1 fallback `NoProviderAvailable`) | `S-6a279f96ace6d04c` (`topic_snapshot_built`) | `false` | `UNDETERMINED: 2` (`0` incomplete) | 2 | `3/3` / `3/3` | none | Claim marked `PARTIALLY_ANTICIPATED` on a Pantheon cultural-impact paper (`gap_alignment=NONE_FOUND`, `UNANCHORED`); both extracted gaps came from an off-topic Turkish aqueduct AR preservation paper | 25.5 min |

## 18 Dec: gap filters, citation grounding, D3 microwave queries

1. `gap-specificity/0.2` (idea mode only): open-ended future-work sentences ("several potential variations of...", "more ... datasets are needed", "further research is needed") are rejected unless they name something concrete (a technical marker). Written from smoke-run sentences, not gold rows.
2. Condition grounding (idea mode): citation markers such as `[1]` or `[3, 7-9]` are removed from the source text before checking numbers, so a small number in a condition is no longer "grounded" by a reference marker.
3. A gap topic filter (cross-encoder score against the idea, cutoff `fact_min_relevance` -9.5) was tried and removed every gap in `R-01MA3JN4ZMDRD62BJSZGY5MGK0` (best score -10.3; the cutoff was calibrated on passages, single sentences score lower). It is now a logged feature only (`gap_specificity.topic_relevance`), never a filter, until a gap-level cutoff is calibrated on probes.
4. D3 queries: two broad queries replaced by `microwave imaging tumor detection` and `passive microwave radiometry thermometry`; new snapshot `S-99dcae7068da6c7d` (8.5 min): 200 papers, 186 full text, 14 abstract-only; 4 titles contain "microwave" (0 in `S-199020d26de27883`). Existing snapshots untouched.
5. Breast-cancer idea on the UI (`R-01MA3MDKPSHXZF207BTWA6BNWH`, 3.6 min with cached pools): 7 gaps, 6 UNDETERMINED, 1 OPEN, 0 incomplete; same gaps as `R-01MA3GENCQE5QX7BGN0Z9B80AR`. Reasons: entailment_below_partly (3), nli_only_no_extracted_evidence (3), coverage_full_text_papers 9<15 (1). No threshold or rule was changed. Also fixed: the time-cap test's float-rounding failure. Full suite 576 passed; ruff and mypy clean.
