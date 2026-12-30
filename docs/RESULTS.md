# GapTrace Evaluation Results and Domain Coverage

> **Scope notice:** Accuracy metrics below were measured **only** on the original 2 domains (`D1` `scm` and `D2` `nlp`) on the dev gold set (`13` rows, `19` headline temporal/open runs). The 3 newly added domains (`D3` `healthcare_medical_ai`, `D4` `cybersecurity_ml`, `D5` `iot_edge_smart_energy`) and topic snapshots have **zero gold rows**.
>
> **UNMEASURED DOMAIN: method is general; accuracy measured only on the original 2 domains.**

---

## Measured results (original 2 domains)

All metrics below are copied verbatim from recorded evaluation artifacts under `runs/eval/` and `docs/INDEX_FINDING.md`. Held-out test evaluation (`data/gold/test/`) has **not** been run.

### E5 gap-status verification and baselines (dev gold set: 13 rows, 19 headline runs)

| System / Run | Date | Source | Coverage | Accuracy on decided | False closure | False PARTIAL | Closed recall | B3 closing-paper Recall@20 | Quote verification |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `E5` (`R-01M8HQ0P08D1CX76DH2NS7YMDF`, ANN) | 2026-11-29 | `runs/eval/R-01M8HQ0P08D1CX76DH2NS7YMDF/e5.json` | `8/19 (42%)` | `4/8 (50%)` | `0/0 (n/a)` | `0/10 (0%)` | `n/a: no gold CLOSED rows in the dev set` | `3/9 (33%)` | `0/0 (n/a)` |
| `B1` (embedding similarity baseline) | 2026-11-29 | `runs/eval/R-01M8HQ0P08D1CX76DH2NS7YMDF/e5.json` | `6/19 (32%)` | `2/6 (33%)` | `2/2 (100%)` | `2/10 (20%)` | `n/a: no gold CLOSED rows in the dev set` | — | — |
| `B2` (LLM-only baseline) | 2026-11-29 | `runs/eval/R-01M8HQ0P08D1CX76DH2NS7YMDF/e5.json` | `19/19 (100%)` | `10/19 (53%)` | `1/1 (100%)` | `6/10 (60%)` | `n/a: no gold CLOSED rows in the dev set` | — | — |
| `E5` (`R-01M98MPQEG8ZDKGRY9P2H098D7,R-01M98RQC2XWSYFH8X5SRNCQWW8`, exact pool search) | 2026-12-07 | `runs/eval/e5_before_after.json` | `9/19 (47%)` | `4/9 (44%)` | `0/0 (n/a)` | `0/10 (0%)` | `n/a` (no gold `CLOSED` row) | `3/9 (33%)` | `0/0 (n/a)` |

Dev gold composition recorded in `runs/eval/R-01M8HQ0P08D1CX76DH2NS7YMDF/e5.json` (`2026-11-29`): `13` rows (`0` skipped placeholders, `1` unsure row `TH-G04`, `2` `confidence_1`, `7` `ai_drafted`, `0` `human_verified`).

### Component evaluations: E1, E4, and Retrieval / HNSW Audit

- **E1 idea formalization retrieval (`runs/eval/R-01M8A40BD83MKTFJA48EHQA8Z4/e1.json`, 2026-11-26):**
  - `6` ideas total (`evaluated`: `3`, `no_anticipating_paper`: `2`, `not_in_snapshot`: `1`), `e1_method_counts`: `llm: 6, rule_baseline: 0`.
  - `found_in_top20`: `e1_llm_queries: 3/3`, `baseline_queries: 3/3`, `idea_text_query: 3/3`.
- **E4 gap-statement extraction (`runs/eval/R-01M8BMEW6TD64CDFPGYTJNQ9N6/e4.json`, 2026-11-26):**
  - `6` rows (`human_verified_rows: 0`).
  - `llm`: `recovered: 3/6`, `near_misses: 1`, `candidates_per_paper: 5.5`, `proposed: 39`, `dropped_unverified: 6`, `drop_rate: 0.1538`, `verification: 33/33 (1.0)`.
  - `regex_baseline`: `recovered: 3/6`, `near_misses: 0`, `candidates_per_paper: 8.67`, `proposed: 56`, `dropped_unverified: 0`, `drop_rate: 0.0`, `verification: 52/52 (1.0)`.
- **Dense retrieval / HNSW audit (`runs/eval/index_finding.json` & `docs/INDEX_FINDING.md`, 2026-12-07):**
  - Snapshot `pgvector` `0.8.7` HNSW index (`ix_chunks_embedding_hnsw`, `m='16'`, `ef_construction='64'`, `hnsw.ef_search=40`, `hnsw.iterative_scan=off`, `embedded_chunks=47625`).
  - Dev retrieval (`eval-retrieval`, `13` rows): only `TH-G02` was measurable (`rank_ann: 1`, `rank_exact: 1`, `Recall@20`: `yes` / `yes`, `dense_ann` & `dense_exact` over `1009` allowed chunks: `ann: 200`, `exact: 200`, `overlap: 200`); `3` rows were `no_closing_paper` (`SY-G10`, `SY-G11`, `TH-G04`) and `9` rows were `closing_paper_not_in_snapshot`.
- **E6 claim alignment (`eval-e6`):** `not run` here (reserved for Phase G only if explicitly requested).

---

## Domain coverage

Output of `uv run python scripts/domain_coverage.py` (collected `2026-12-18` after all 3 Phase B builds completed):

| Domain | Name | Measured | Snapshot | Status | Papers | Full text | Abstract-only | Evidence mode | Date built |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| D1 | `scm` | yes | `S-cf65e55767dd7a97` | built | 60 | 20 | 40 | `abstract_only` | 2026-11-25 |
| D2 | `nlp` | yes | `S-b52ec2bcfe23c873` | built | 60 | 52 | 8 | `full_text` | 2026-11-26 |
| D3 | `healthcare_medical_ai` | no | `S-199020d26de27883` | built | 200 | 188 | 12 | `full_text` | 2026-12-17 |
| D4 | `cybersecurity_ml` | no | `S-a35e7c8555053bc5` | built | 100 | 93 | 7 | `full_text` | 2026-12-17 |
| D5 | `iot_edge_smart_energy` | no | `S-2157858a4b84cdbf` | built | 100 | 92 | 8 | `full_text` | 2026-12-17 |

*(Each unmeasured domain carries the required banner: `UNMEASURED DOMAIN: method is general; accuracy measured only on the original 2 domains`.)*

---

## Smoke tests (unmeasured)

- **Label:** `UNMEASURED DOMAIN: method is general; accuracy measured only on the original 2 domains.`
- **Results:** See [DOMAIN_EXPANSION_LOG.md](file:///c:/Users/Shreyas/Documents/GAPTRACE/docs/DOMAIN_EXPANSION_LOG.md) (**Phase C** and **Phase D: smoke tests through the UI path**), along with raw per-run logs in `runs/eval_scope/smoke_domains.jsonl`.
- These UI smoke tests exercise routing, snapshot selection, report banners, quote verification, and export gates only; they contain **no gold ground truth** and measure **no accuracy**.

---

## Limits

- **Small $N$ and no significance claims:** The E5 dev gold evaluation covers `13` rows / `19` runs total; no statistical significance claims are made.
- **Gold provenance:** Dev gold rows are partly AI-drafted (`7/13` `ai_drafted`) and `0/13` are human-verified (`runs/eval/R-01M8HQ0P08D1CX76DH2NS7YMDF/e5.json`).
- **No `CLOSED` gold row:** There are `0` gold `CLOSED` rows in the dev set, so closed recall cannot be measured on dev (`closed_recall`: `n/a: no gold CLOSED rows in the dev set`).
- **Closing-paper availability on arXiv:** Closure-pool verification requires readable full text; closers outside open/arXiv-readable PDFs cannot be verified with full-text evidence (`closing_paper_not_in_snapshot`: `9/13` dev retrieval rows).
- **Held-out set status:** `data/gold/test/` is held out (not blind, as it sits in the repository) and has **not** been opened or run.

## Held-out evaluation (D-195, 29–30 Dec 2026)

This section is separate from the dev results above and does not change any of them. The full report is in [HELDOUT_RESULTS.md](HELDOUT_RESULTS.md).

- **Set:** Ananya's set of 10 gap rows (AN-G01..G10) and 4 ideas (AN-I01..I04). Every row is human-verified by one labeller and AI-drafted, so the set is held-out, not blind. It is in `data/gold/heldout/`, not `data/gold/test/`.
- **System:** git `ce9958a`, `e5-rules-3`, exact pool search. One scored run: `R-01MB1A675BHPXBZBPKCHEPXYHS`. Attempt 1 ran without frozen conditions and is not scored.
- **E5, all 15 runs:**
  - False closure: 0/9 gold-not-CLOSED rows (B2: 2/9).
  - Before runs that gave CLOSED or PARTIAL early: 0/5.
  - Coverage: 7/15. Accuracy on decided: 5/7. Accuracy over all runs: 5/15.
  - CLOSED recall: 0/1. That is one row.
- **E5 headline, 11 runs without the confidence-1 rows:** coverage 6/11, accuracy on decided 4/6, false PARTIAL 0/8.
- **E5 behaviour:** every verdict E5 reached was OPEN. It never assigned PARTIALLY_ADDRESSED or CLOSED, so it detected no closure on this set.
- **B3 closing-paper recall@20:** 0/4 after runs with a pool.
- **E6:**
  - Anticipation recall: 2/2. The known papers were force-included in the snapshots.
  - False anticipation: 0/2 (repo, ANTICIPATED only); 2/2 when PARTIALLY_ANTICIPATED is counted.
