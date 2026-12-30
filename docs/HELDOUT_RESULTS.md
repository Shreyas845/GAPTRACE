# Held-out evaluation (D-195)

One-time evaluation on Ananya's human-verified set, run 29–30 Dec 2026 under D-195. **This set is held-out, not blind:** AI drafted the rows, and one person (Ananya) verified them. Every number below is read from the files listed in "Raw outputs". The report states counts and fractions only, with no significance claims.

## System under test

| Item | Value |
| --- | --- |
| Code | git `ce9958a37c76c52c4ef009df7de19a0870a8a2b1` (branch `phase-5u-ui`). No code, rule, threshold, prompt, model or retrieval setting was changed for this evaluation. |
| Rules | `e5-rules-3`; NLI thresholds 0.80 / 0.50; coverage guard of 15 full-text papers |
| Pool search | exact, filter-first (D-188) |
| Profile | `fast` |
| LLMs | groq `openai/gpt-oss-120b`, google_ai_studio `gemini-2.5-flash`, openrouter `nvidia/nemotron-3-ultra-550b-a55b:free`; ollama off |
| Local models | embedder `BAAI/bge-base-en-v1.5`, NLI `cross-encoder/nli-deberta-v3-small`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Packages | torch 2.11.0+cu128, sentence-transformers 6.3.0, transformers 5.24.0, pymupdf 2.1, langgraph 1.2.24, httpx 0.28.1 |
| Gold files | `data/gold/heldout/gaprows_ananya.csv`, sha256 `d71e5b24…294b4`; `data/gold/heldout/ideas_ananya.csv`, sha256 `5e8ded30…bc023b` (full hashes in `runs/eval_heldout/LOCK`). Read through `GAPTRACE_GOLD_DEV_DIR=data/gold/heldout`. No frozen manifest existed, so the pasted files are the reference. |
| Lock | `runs/eval_heldout/LOCK`, created 2026-12-29 18:56:35 +05:30 |

## What ran

| Stage | Command | Run ID | Time (IST) |
| --- | --- | --- | --- |
| E5 attempt 1 (kept, not scored) | `eval-e5 --llm real --max-calls 600` | `R-01MB0ZPQYYQPVJYTZFQYR36KMM` | 29 Dec 18:56–19:04 |
| Freeze closure conditions | `conditions --all-rows --llm real` | `R-01MB1068QHSMEQ5X1RRT1F3JVS` | 19:05–19:06 |
| E5 attempt 2, with B1/B2/B3 (scored) | `eval-e5 --llm real --max-calls 600` | `R-01MB1A675BHPXBZBPKCHEPXYHS` | 19:06, hung 19:28–22:00, resumed 21:59, finished 23:36 |
| Held-out snapshots, force-included | `build-corpus --domain scm` / `--domain nlp --snapshot-as-of 2026-12-01 --profile fast --limit 60` | `S-ccff7d8a9d9e5ee1` (scm), `S-84f7fbb2520b4253` (nlp) | 23:36–00:36, 00:36–00:47 |
| Ideas AN-I01, AN-I02 | `eval-e6 --llm real --no-pools --as-of 2026-12-01` with both snapshots | `R-01MB1KXCDYEHEWRJZHWGD16PFV`, `R-01MB1M8XG120MPWDPTHX4107KY` | 30 Dec 00:49–01:02 |
| Ideas AN-I03, AN-I04 (deviation, see below) | `runs/eval_heldout/run_targeting_ideas.py` | attempt 1 failed; rerun `R-01MB1NFXAGC91XDH8HH6YGS2XN`, `R-01MB1NQR8XR8ZKYRAMKAZWWNHZ` | 01:02–01:16 (failed), 01:17–01:24 |

### Attempts, reruns and why (all logged in `runs/eval_heldout/LOCK.reruns.log`)

1. **E5 attempt 1 ran without frozen closure conditions.** The dev procedure freezes conditions with `gaptrace conditions --all-rows` before `eval-e5`, and I left that step out. All 15 runs came back UNDETERMINED with `conditions_not_formed`; the run made 0 LLM calls and built no pools. Attempt 1 says nothing about accuracy. Its output is kept in `runs/eval_heldout/e5_attempt1_R-01MB0ZPQYYQPVJYTZFQYR36KMM.json`. Shreyas approved attempt 2, with the conditions step added and nothing else changed.
2. **Conditions:** frozen for 9 of 10 gaps. **AN-G07 got `conditions_not_formed`** after 2 attempts. That is a result, and AN-G07 is counted below.
3. **E5 attempt 2 hung** while building AN-G02's closure pool. From 19:28 to 22:00 the process used no CPU, ran no database query and wrote nothing to the log. I treated it as an infrastructure hang, stopped it, and resumed with identical config. AN-G01's stored verdicts were reused, and the run finished with exit 0.
4. **AN-I03 and AN-I04 attempt 1 failed on infrastructure:**
   - **AN-I03:** a network outage on this machine. Every provider (groq, openrouter, google) returned `transport error ConnectError` between 19:20Z and 19:46Z, so its E6 extraction failed.
   - **AN-I04:** a Windows file lock. It crashed on `PermissionError … .cache\llm\quota.tmp` before a run folder existed.
   
   Both were rerun with identical config. Attempt 1 is kept in `runs/eval_heldout/e6_targeting_ideas_attempt1.json`. AN-I01 and AN-I02 completed the first time and were not rerun.

No run was repeated to change a number.

### Deviation: AN-I03 and AN-I04

`eval-e6` scores only GAP_TARGETING ideas that have a `target_row_id`, and these two have none. They were therefore run through the same `run_pipeline` call that `eval-e6` makes, with `--no-pools` (`store_db=False`), and scored with the repo's own `E6IdeaResult.false_anticipation`. The gap link is **not applicable**.

### LLM providers and privacy

- **Idea-text prompts:** every one went to Groq only, over all idea runs: `e1_formalize` 6, `e6_anticipation` 60, `e7_feasibility` 6, `e6_second_opinion` 2. Paper-text prompts also used Google AI Studio and OpenRouter, as the privacy routing allows.
- **Provider fallbacks:**
  - **OpenRouter:** returned HTTP 401 on every one of the 11 `e5_condition_critic` calls in the conditions run; Google AI Studio answered instead. It also returned HTTP 401 on 23 calls during the idea runs.
  - **Google AI Studio:** returned HTTP 503 3 times.
  - **Groq:** returned its per-minute 429 limit 340 times during the idea runs. The client backed off and the runs completed.
  - **Cerebras:** skipped, because it has no key.
- **Quota:** no daily limit was hit, and no run ended INCOMPLETE because of a quota.

## Data and leakage checks

- **Rows:** 10 gap rows and 4 ideas loaded, with 0 skipped, 0 UNSURE and 0 invalid. All are HUMAN_VERIFIED and AI_DRAFTED. AN-G01 and AN-G07 have confidence 1.
- **NOT EVALUABLE:** none. All 10 source papers were downloaded and the harness located each gap quote in them (`quote located: yes`).
- **Quote check against arXiv v1:** not run by the harness. It was done during drafting, per the row notes.
- **Dev overlap:** no dev row shares a source or closing paper with these rows.
- **Held-out papers already in the database before this run**, as closure-pool candidates of dev gaps from 25 Nov to 10 Dec, none in any snapshot:

| arXiv ID | Held-out role | Paper ID |
| --- | --- | --- |
| 2204.13378 | AN-G02 source | P-ff22268bfffb7600 |
| 2212.07684 | AN-G02 closing paper | P-02006f0a2db1638f |
| 2504.16711 | AN-I02 anticipating paper | P-22fc0f3249acdaf5, P-e455555a2aa9aa60 |
| 2510.04272 | AN-I01 anticipating paper | P-5b8612de83661c01 |

- **Run folders and LLM cache:** before the run they held 0 mentions of held-out IDs.
- **Closing papers' resolved dates:**

| Row | Closing paper | Gold date | Resolved available date | Earlier than gold? |
| --- | --- | --- | --- | --- |
| AN-G01 | arXiv:2609.36578 | 29-09-2026 | 2026-09-29 (arxiv.v1) | no |
| AN-G02 | arXiv:2212.07684 | 15-12-2022 | 2022-12-15 (arxiv.v1) | no |
| AN-G03 | arXiv:2510.01115 | 01-10-2025 | not resolved: never retrieved by any pool | n/a |
| AN-G05 | arXiv:2511.00039 | 28-10-2025 | not resolved: never retrieved by any pool | n/a |
| AN-G07 | arXiv:2411.05882 | 08-11-2024 | not resolved: no pool (conditions not formed) | n/a |

- **Temporal safety of the "before" pools:**
  - In the separate before pools (AN-G01, AN-G02, AN-G05), 0 selected papers have an available date after the pool's as-of date.
  - AN-G03's before run reused its after pool (`GP-29fc95dabe2cb9f7`). That is the repo's D6 design: verification at an earlier date filters the pool by `available_date <= as_of` (`pool_papers_as_of`).
  - AN-G01's closer is in its pools but was not selected.

## E5 results

The repo's dates apply:
- **Before runs:** closing date − 1 day, with gold OPEN.
- **After runs:** closing date + 30 days.
- **OPEN rows:** the run date, 2026-12-29.

That gives 15 runs. The repo's headline leaves out the confidence-1 rows (V12), which gives 11 runs.

### Per-row results (metric 10)

| Row | Gold | Conf. | Run | As of | E5 | B1 | B2 | E5 reason when UNDETERMINED | Flags from notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AN-G01 | PARTIALLY_ADDRESSED | 1 | after | 2026-10-29 | UNDETERMINED | UNDETERMINED | OPEN | conditions_undetermined | confidence 1 |
| AN-G01 | (OPEN) | 1 | before | 2026-09-28 | OPEN | UNDETERMINED | OPEN | | confidence 1 |
| AN-G02 | CLOSED | 2 | after | 2023-01-14 | OPEN | PARTIALLY_ADDRESSED | PARTIALLY_ADDRESSED | | |
| AN-G02 | (OPEN) | 2 | before | 2022-12-14 | OPEN | PARTIALLY_ADDRESSED | PARTIALLY_ADDRESSED | | |
| AN-G03 | PARTIALLY_ADDRESSED | 2 | after | 2025-10-31 | UNDETERMINED | PARTIALLY_ADDRESSED | OPEN | conditions_undetermined | possible earlier non-arXiv closer |
| AN-G03 | (OPEN) | 2 | before | 2025-09-30 | UNDETERMINED | UNDETERMINED | PARTIALLY_ADDRESSED | conditions_undetermined (incl. coverage 3<15 full text) | possible earlier non-arXiv closer |
| AN-G04 | OPEN | 2 | open | 2026-12-29 | OPEN | PARTIALLY_ADDRESSED | OPEN | | non-arXiv works read at abstract level |
| AN-G05 | PARTIALLY_ADDRESSED | 2 | after | 2025-11-27 | OPEN | PARTIALLY_ADDRESSED | PARTIALLY_ADDRESSED | | |
| AN-G05 | (OPEN) | 2 | before | 2025-10-27 | OPEN | PARTIALLY_ADDRESSED | PARTIALLY_ADDRESSED | | |
| AN-G06 | OPEN | 2 | open | 2026-12-29 | UNDETERMINED | UNDETERMINED | PARTIALLY_ADDRESSED | conditions_undetermined | |
| AN-G07 | PARTIALLY_ADDRESSED | 1 | after | 2024-12-08 | UNDETERMINED | not run | not run | conditions_not_formed | confidence 1 |
| AN-G07 | (OPEN) | 1 | before | 2024-11-07 | UNDETERMINED | not run | not run | conditions_not_formed | confidence 1 |
| AN-G08 | OPEN | 2 | open | 2026-12-29 | UNDETERMINED | UNDETERMINED | CLOSED | conditions_undetermined | partial-closer judgement |
| AN-G09 | OPEN | 2 | open | 2026-12-29 | UNDETERMINED | UNDETERMINED | CLOSED | conditions_undetermined | partial-closer judgement |
| AN-G10 | OPEN | 2 | open | 2026-12-29 | OPEN | UNDETERMINED | PARTIALLY_ADDRESSED | | partial-closer judgement |

"(OPEN)" is the gold for a before run under the repo's retrodiction convention. B1 and B2 were not run on AN-G07, because no conditions and therefore no pool existed.

UNDETERMINED reason codes per condition, for the E5 headline runs, as printed by eval-e5:

| Reason code | Conditions |
| --- | --- |
| strength_not_applicable | 6 |
| nli_only_no_extracted_evidence | 5 |
| coverage_full_text_papers:3<15 | 1 |
| entailment_below_partly | 1 |
| no_supporting_evidence | 1 |

### Metrics 1–5: both definitions

| Metric | Definition | Runs | E5 | B1 | B2 |
| --- | --- | --- | --- | --- | --- |
| 1. False closure (headline) | requested: CLOSED among the 9 gold-not-CLOSED rows at the current date (after run, or the open run) | 15 | **0/9** | 0/9 | 2/9 (AN-G08, AN-G09) |
| 1. False closure | repo (D-160): wrong CLOSED / all CLOSED | 11 | 0/0 (n/a) | 0/0 (n/a) | 2/2 |
| False PARTIAL | repo (D-160): PARTIALLY_ADDRESSED on gold-OPEN runs | 11 | 0/8 | 3/8 | 5/8 |
| 2. Temporal check | before runs that did not give CLOSED or PARTIAL early | 15 | 5/5 | 3/5 (1 of the 3 not run) | 2/5 (1 of the 2 not run) |
| 3. Coverage | requested: decided / all runs | 15 | 7/15 | 6/15 | 13/15 |
| 3. Coverage | repo: decided / runs with INCOMPLETE left out (0 INCOMPLETE) | 11 | 6/11 | 6/11 | 11/11 |
| 4. Accuracy on decided | | 15 | 5/7 | 2/6 | 3/13 |
| 4. Accuracy on decided | repo headline | 11 | 4/6 | 2/6 | 2/11 |
| 4. Accuracy over all runs (abstain = miss) | | 15 | 5/15 | 2/15 | 3/15 |
| 4. Accuracy over all runs (abstain = miss) | headline | 11 | 4/11 | 2/11 | 2/11 |
| 5. CLOSED recall | AN-G02 after only | 1 | 0/1 | 0/1 | 0/1 |

CLOSED recall rests on **one row** and means almost nothing. E5 gave AN-G02 OPEN after its closing paper. Both of its conditions were UNMET, and the closing paper was not in its pool.

E5 assigned no CLOSED and no PARTIALLY_ADDRESSED on any of the 15 runs. Every verdict it reached was OPEN. It was correct on the 5 decided runs whose gold is OPEN, and wrong on AN-G02 after (gold CLOSED) and AN-G05 after (gold PARTIALLY_ADDRESSED). After a closing paper, it never moved to PARTIALLY_ADDRESSED or CLOSED. AN-G02 and AN-G05 stayed OPEN, AN-G03 and AN-G07 stayed UNDETERMINED, and AN-G01 went from OPEN to UNDETERMINED. So it detected no closure on this set.

Ablations recomputed from stored features (headline, 11 runs), as printed by eval-e5:

| Variant | Coverage | Accuracy on decided | False closure | Changed runs |
| --- | --- | --- | --- | --- |
| E5 | 6/11 | 4/6 | 0/0 | 0 |
| without NLI | 8/11 | 6/8 | 0/0 | 2 |
| without self-description exclusion | 6/11 | 4/6 | 0/0 | 0 |
| without second opinion | 6/11 | 4/6 | 0/0 | 0 |

### Metric 6: closing-paper recall@20 (B3)

- **Requested version:** 0/4 after runs with a pool (AN-G01, AN-G02, AN-G03, AN-G05). AN-G07 has no pool.
- **Repo headline:** 0/3.
- **Where the closing papers were:**
  - AN-G01's closer is in the pool but was not selected.
  - AN-G02's closer is in no held-out pool. It is in a dev pool (`GP-401ee50703c561ee`, rank 27).
  - The closers of AN-G03, AN-G05 and AN-G07 were never retrieved into the database at all.

### Metric 7: quote verification

- **E5:** 0 quotes checked and 0 unverified. No E5 verdict cited evidence: every decided verdict was OPEN with UNMET conditions, which cites none.
- **Idea runs (E6):** 58 quotes proposed, 47 verified, and 11 dropped as unverified. Dropped quotes are not shown.

### Metric 8: confusion matrices (gold → predicted, all 15 runs)

| Gold | E5 | B1 | B2 |
| --- | --- | --- | --- |
| CLOSED (1) | OPEN 1 | PARTIALLY_ADDRESSED 1 | PARTIALLY_ADDRESSED 1 |
| PARTIALLY_ADDRESSED (4) | UNDETERMINED 3, OPEN 1 | PARTIALLY_ADDRESSED 2, UNDETERMINED 1, not run 1 | OPEN 2, PARTIALLY_ADDRESSED 1, not run 1 |
| OPEN, incl. before runs (10) | OPEN 5, UNDETERMINED 5 | UNDETERMINED 6, PARTIALLY_ADDRESSED 3, not run 1 | PARTIALLY_ADDRESSED 5, OPEN 2, CLOSED 2, not run 1 |

### Metric 11: sensitivity to the confidence-1 rows (AN-G01, AN-G07)

| | E5, with (15 runs) | E5, without (11 runs) | B1, with | B1, without | B2, with | B2, without |
| --- | --- | --- | --- | --- | --- | --- |
| False closure (requested) | 0/9 | 0/7 | 0/9 | 0/7 | 2/9 | 2/7 |
| Coverage | 7/15 | 6/11 | 6/15 | 6/11 | 13/15 | 11/11 |
| Accuracy on decided | 5/7 | 4/6 | 2/6 | 2/6 | 3/13 | 2/11 |
| Temporal check | 5/5 | 3/3 | 3/5 | 1/3 | 2/5 | 0/3 |

## E6 idea results (metric 9)

The ideas ran on the held-out snapshots, force-included:
- **scm `S-ccff7d8a9d9e5ee1`:** 60 papers; 35% parsed as full text.
- **nlp `S-84f7fbb2520b4253`:** 60 papers; 92% parsed as full text.

Each snapshot force-included 6 gold papers (5 sources and 1 anticipating paper), with none missing. Under the dev convention, closing papers are never forced.

| Idea | Type | Run | Claims | Anticipation labels | Known paper in snapshot / among candidates / named | Alignment | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AN-I01 | ANTICIPATED (arXiv:2510.04272) | R-01MB1KXCDYEHEWRJZHWGD16PFV | 4 | PARTIALLY_ANTICIPATED 4 | yes / yes / yes (in all 4 claims) | NONE_FOUND 3, DIRECT 1 | UNANCHORED 4 |
| AN-I02 | ANTICIPATED (arXiv:2504.16711) | R-01MB1M8XG120MPWDPTHX4107KY | 4 | ANTICIPATED 2, PARTIALLY_ANTICIPATED 2 | yes / yes / yes (in all 4 claims) | ENABLING 2, NONE_FOUND 2 | UNANCHORED 4 |
| AN-I03 | GAP_TARGETING | R-01MB1NFXAGC91XDH8HH6YGS2XN | 4 | NONE_FOUND_IN_SCOPE 1, PARTIALLY_ANTICIPATED 3 | n/a | ENABLING 3, DIRECT 1 | UNANCHORED 4 |
| AN-I04 | GAP_TARGETING | R-01MB1NQR8XR8ZKYRAMKAZWWNHZ | 4 | PARTIALLY_ANTICIPATED 4 | n/a | ENABLING 4 | UNANCHORED 4 |

| Metric | Value |
| --- | --- |
| Anticipation recall: the known paper is named (repo) | 2/2 |
| Any ANTICIPATED or PARTIALLY_ANTICIPATED label on ANTICIPATED ideas | 2/2 (AN-I01 only PARTIALLY_ANTICIPATED) |
| Known paper in snapshot | 2/2, by construction: the anticipating papers were force-included |
| Known paper among candidates | 2/2 |
| False anticipation, repo version (any claim ANTICIPATED, on GAP_TARGETING ideas) | 0/2 |
| False anticipation, also counting PARTIALLY_ANTICIPATED | 2/2 (AN-I03: 3 of 4 claims; AN-I04: 4 of 4 claims) |
| Gap link | not applicable (no target row) |
| Incomplete idea runs | 0/4 after the logged infrastructure rerun (attempt 1: 2/4 failed) |

**Reading the idea results:**
- **Outcomes:** every claim's outcome is UNANCHORED. The ideas ran with `--no-pools`, so the aligned gaps were never verified, and the alignment reason is `aligned_gap_undetermined` or `no_aligned_gap`. The outcome labels therefore say nothing here.
- **Targeted papers:** the papers the notes name for AN-I03 (arXiv:2510.01115) and AN-I04 (arXiv:2406.16167) are in neither snapshot, because papers without a target row are not force-included.
- **Shared paper:** AN-I03's aligned gaps include one from arXiv:2509.10469, which is AN-G03's source paper.

## Metric 12: comparison with the dev set

The two sets are shown side by side and not averaged. Each column has its own rows, its own runs and a different labelling process.

| Metric (E5 headline) | dev (13 rows, 0 human-verified, 7 AI-drafted) | held-out (10 gap rows + 4 ideas, human-verified by one labeller) |
| --- | --- | --- |
| Headline runs | 19 | 11 |
| Coverage | 9/19 | 6/11 |
| Accuracy on decided | 4/9 | 4/6 |
| False closure (D-160) | 0/0 | 0/0 |
| False PARTIAL | 0/10 | 0/8 |
| CLOSED recall | n/a (no gold CLOSED row) | 0/1 |
| B3 closing-paper recall@20 | 3/9 | 0/3 |
| Quote verification | 0/0 | 0/0 |
| B1 coverage / accuracy / false closure | 6/19 / 2/6 / 2/2 | 6/11 / 2/6 / 0/0 |
| B2 coverage / accuracy / false closure | 19/19 / 10/19 / 1/1 | 11/11 / 2/11 / 2/2 |
| E6 anticipation recall / false anticipation (repo) | not run (no stored eval-e6 output) | 2/2 / 0/2 |

**Sources for the dev column:**
- **E5:** `runs/eval/e5_before_after.json`, exact pool search (D-188), the same mode as the held-out run.
- **B1 and B2:** `runs/eval/R-01M8HQ0P08D1CX76DH2NS7YMDF/e5.json`, from 2026-11-29 under approximate (ANN) search. No exact-search baseline numbers are stored for dev.

## Limits

- **Size:** the set is small, 10 gap rows and 4 ideas. Every number is a count over that, and none carries a significance claim.
- **Labelling:**
  - All rows were verified by one person, Ananya. There is no second annotator and no agreement measure.
  - AI drafted the rows, so the set is **held-out, not blind**.
  - Two rows are confidence 1, and six carry judgement flags in their notes.
- **What the gold labels mean:**
  - OPEN means "nothing found by these searches", not that no closing work exists.
  - CLOSED has one row, so CLOSED recall is close to meaningless.
- **Scope:**
  - Two domains only: supply chain and retrieval-augmented and efficient language models.
  - Closing papers are limited to ones readable on arXiv. AN-G03's notes mention a possible earlier non-arXiv closer.
- **E5 attempts:** attempt 1 ran without the conditions step and is not scored. Attempt 2 was resumed once after an infrastructure hang.
- **AN-I03 and AN-I04:** they were scored outside the `eval-e6` command (a recorded deviation), and their first attempt failed on infrastructure and was rerun.
- **Prior exposure:** the 5 held-out papers listed above were already in the database as dev closure-pool candidates before the evaluation. They were in no snapshot, and the LLM cache had no prompt mentioning a held-out ID.
- **Known papers in snapshot:** "known paper in snapshot" is 2/2 by construction, because the dev convention force-includes the anticipating papers.
- **Snapshot routing:** the two new snapshots are now the latest scm and nlp snapshots in the database. Routing for typed ideas and the demo stays pinned to `S-cf65e55767dd7a97` and `S-b52ec2bcfe23c873` in `domains.yaml`. Commands that default to the latest domain snapshot, such as `eval-e6` without `--snapshot`, will now pick the held-out snapshots.

## Raw outputs (`runs/eval_heldout/`)

| File | Contents |
| --- | --- |
| `LOCK`, `LOCK.reruns.log` | system under test, hashes, every attempt and rerun with its reason |
| `e5_attempt2_R-01MB1A675BHPXBZBPKCHEPXYHS.json` | the scored eval-e5 output (copy of `runs/eval/R-01MB1A675BHPXBZBPKCHEPXYHS/e5.json`) |
| `e5_attempt1_R-01MB0ZPQYYQPVJYTZFQYR36KMM.json` | attempt 1, unscored |
| `e5_runs.csv` | one line per E5 run: gold, E5, B1, B2, conditions, reasons, pool, recall@20, quotes |
| `e5_metrics.json`, `compute_e5_metrics.py` | metrics 1–8 and 11 in both versions, and the script that computes them from the eval-e5 output |
| `e6_ideas_summary.json`, `summarise_ideas.py` | per-claim E6 labels, alignments, outcomes, named papers and quote counts for the 4 ideas |
| `e6_targeting_ideas.json`, `e6_targeting_ideas_attempt1.json`, `run_targeting_ideas.py` | AN-I03 and AN-I04 scoring (rerun and failed attempt 1) and the driver |
| `e5_attempt1.log`, `e5_attempt2.log`, `e5_attempt2_resume1.log`, `snapshots.log`, `ideas.log`, `ideas_rerun1.log` | console logs |
| `runs/R-01MB1068QHSMEQ5X1RRT1F3JVS/conditions_review.md` | the frozen conditions |
