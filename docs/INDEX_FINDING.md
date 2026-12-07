# Index finding: approximate vector search drops closure-pool candidates

Status: sections 1 to 4 are the measurement (2026-12-07, before any change); section 5 is the change it led to (D-188). Data:
`runs/eval/index_finding.json`, made by `scripts/index_finding.py` (embedder and reranker
only; no LLM call; no verdict; nothing stored). Dev gold was read only to name each row's
closing paper. `data/gold/test/` was not opened.

## 1. Index, settings and where the filter applies

| Item | Value |
| --- | --- |
| Index | HNSW on `chunks.embedding`, `vector_cosine_ops`, `m = 16`, `ef_construction = 64` (pgvector 0.8.7, PostgreSQL 16.16) |
| Rows in the index | 47,625 embedded chunks (the whole corpus, every snapshot and pool) |
| `hnsw.ef_search` | 40 (default; never set by the code) |
| `hnsw.iterative_scan` | `off` for closure pools (default); `relaxed_order` for snapshot retrieval (`engines/e2_corpus/retrieval.py`) |
| `hnsw.max_scan_tuples` | 20,000 (default) |
| IVFFlat / `probes` | not used |
| Closure pool query | `pool_passages` (`engines/e2_corpus/pool.py`): `WHERE chunk_id IN (pool chunks) ORDER BY embedding <=> q LIMIT 60` (`DENSE_CANDIDATES = 60`); the cross-encoder then keeps the top 10 per condition (fast profile) |
| Snapshot (E2) query | same pattern with `LIMIT 200` (`retrieval_candidates`, fast) |
| Where the filter applies | Chosen per query by the planner. When it uses the HNSW index, the scan returns about `ef_search` = 40 nearest chunks of the whole corpus and the pool filter is applied **after** the scan (`Index Scan using ix_chunks_embedding_hnsw ... Filter: chunk_id = ANY(...)`), so only the few of those 40 that belong to the pool survive. When it does not use the index (`Bitmap Index Scan on pk_chunks` then `Sort`), the filter applies first and the result is exact. Example plans: GP-b2fd3ec9b73e32b9 (1,678 chunks) takes the HNSW path; GP-d9c48a39e5b74724 (844 chunks) takes the exact path. |

Consequences: which chunks survive the HNSW path depends on every other chunk in the index,
so adding chunks anywhere (for example the TH-I04 run's 3,311 chunks on 2026-12-07) changes a
pool's candidates. The planner's choice also depends on table statistics. This is the cause
of the TH-I06 and TH-I04 offline replay misses.

## 2. Closure pools: ANN versus exact candidates

"ANN" is the query exactly as the code runs it today. "Exact" is the same query with index
scans off: filter to the pool's chunks first, then exact cosine distance. Numbers are per
frozen condition, in condition-ID order. "Overlap" is the number of ANN candidates that are
also exact candidates. Pools for dev rows come from the latest stored `eval-e5` run
(R-01M8HQ0P08D1CX76DH2NS7YMDF), at each row's before and after dates. Demo pools are those
of the last runs of TH-I06 (R-01M98G98XYT6QQEY9574TJP0BN), TH-I04
(R-01M982DMYHJ0Z2BCD9M84PNCWG) and TH-I01 (R-01M981FEAHSM6ZCTV5CSHZC3PW) at 2026-12-01. A
closing paper "in ANN" or "in exact" means at least one of its chunks is among the
candidates; "-" means the row has no known closing paper. Demo gaps have none.

| Pool use | Pool | As of | Pool chunks | ANN candidates | Exact candidates | Overlap | Closing paper in pool | in ANN | in exact |
| --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- |
| HA-G01 after | GP-24f143765ca5a082 | 2023-11-25 | 1307 | 60 / 60 | 60 / 60 | 60 / 60 | yes | yes | yes |
| HA-G01 before | GP-24f143765ca5a082 | 2023-10-25 | 1161 | 60 / 60 | 60 / 60 | 60 / 60 | no | no | no |
| HA-G09 after | GP-389600ffa4e05d98 | 2020-11-03 | 719 | 60 / 60 / 60 | 60 / 60 / 60 | 60 / 60 / 60 | yes | yes | yes |
| HA-G09 before | GP-37a44fad75283369 | 2020-10-03 | 1014 | 60 / 60 / 60 | 60 / 60 / 60 | 60 / 60 / 60 | no | no | no |
| HA-G10 after | GP-9411316c71daefc6 | 2026-06-11 | 766 | 60 / 60 / 60 | 60 / 60 / 60 | 60 / 60 / 60 | yes | yes | yes |
| HA-G10 before | GP-9411316c71daefc6 | 2026-05-11 | 674 | 60 / 60 / 60 | 60 / 60 / 60 | 60 / 60 / 60 | no | no | no |
| SY-G09 after | GP-464a5aaa27cb5bf3 | 2026-02-03 | 950 | 60 / 60 | 60 / 60 | 60 / 60 | no | no | no |
| SY-G09 before | GP-464a5aaa27cb5bf3 | 2026-01-03 | 841 | 60 / 60 | 60 / 60 | 60 / 60 | no | no | no |
| SY-G10 open | GP-67f6ce325d230d12 | 2026-11-29 | 512 | 60 / 60 / 60 | 60 / 60 / 60 | 60 / 60 / 60 | - | - | - |
| SY-G11 open | GP-c8dc29b5ef1f063e | 2026-11-29 | 820 | 60 / 60 | 60 / 60 | 60 / 60 | - | - | - |
| SY-G12 after | GP-bc74af8bfd1e4390 | 2024-06-22 | 1032 | 60 | 60 | 60 | yes | no | no |
| SY-G12 before | GP-bc74af8bfd1e4390 | 2024-05-22 | 1012 | 60 | 60 | 60 | no | no | no |
| TH-G01 after | none stored | 2022-01-01 | - | - | - | - | - | - | - |
| TH-G01 before | none stored | 2021-12-01 | - | - | - | - | - | - | - |
| TH-G02 after | GP-4bf677e13cb93388 | 2023-06-22 | 1139 | 60 / 60 / 60 | 60 / 60 / 60 | 60 / 60 / 60 | no | no | no |
| TH-G02 before | GP-4bf677e13cb93388 | 2023-05-22 | 893 | 60 / 60 / 60 | 60 / 60 / 60 | 60 / 60 / 60 | no | no | no |
| TH-G03 after | GP-84a604899f78b3c1 | 2023-12-06 | 1311 | 60 / 60 / 60 | 60 / 60 / 60 | 60 / 60 / 60 | no | no | no |
| TH-G03 before | GP-84a604899f78b3c1 | 2023-11-05 | 1311 | 60 / 60 / 60 | 60 / 60 / 60 | 60 / 60 / 60 | no | no | no |
| TH-G05 after | GP-8ea140fe40837f85 | 2023-11-11 | 1598 | 23 / 6 | 60 / 60 | 23 / 6 | no | no | no |
| TH-G05 before | GP-8ea140fe40837f85 | 2023-10-11 | 1241 | 60 / 60 | 60 / 60 | 60 / 60 | no | no | no |
| TH-G06 after | GP-b1332dbbfa330d74 | 2024-05-25 | 1749 | 3 / 13 | 60 / 60 | 3 / 13 | yes | no | yes |
| TH-G06 before | GP-b1332dbbfa330d74 | 2024-04-24 | 1628 | 2 / 13 | 60 / 60 | 2 / 13 | no | no | no |
| TH-I06 G-031f711eee31042e | GP-122cb1171c2cd38c | 2026-12-01 | 1665 | 11 / 2 | 60 / 60 | 11 / 2 | - | - | - |
| TH-I06 G-21897bb93be92ee8 | GP-b2fd3ec9b73e32b9 | 2026-12-01 | 1678 | 10 / 19 | 60 / 60 | 10 / 19 | - | - | - |
| TH-I06 G-21d46f505856b9c2 | GP-2704212edc002996 | 2026-12-01 | 1382 | 60 / 60 | 60 / 60 | 60 / 60 | - | - | - |
| TH-I06 G-22fb1e3a18c0f952 | GP-d9c48a39e5b74724 | 2026-12-01 | 844 | 60 / 60 | 60 / 60 | 60 / 60 | - | - | - |
| TH-I06 G-259d7ada93abd436 | GP-218fac35f1f9a2de | 2026-12-01 | 1307 | 60 / 60 / 60 | 60 / 60 / 60 | 60 / 60 / 60 | - | - | - |
| TH-I06 G-3691c373c7f23c7b | GP-5d1c9495cbca7f33 | 2026-12-01 | 1895 | 13 / 15 | 60 / 60 | 13 / 15 | - | - | - |
| TH-I06 G-3b4e0b11a9b70090 | GP-a9a4211d9cb67e62 | 2026-12-01 | 1714 | 9 / 18 | 60 / 60 | 9 / 18 | - | - | - |
| TH-I06 G-43e4e28ef4f063cc | GP-877f86e6fa9493f3 | 2026-12-01 | 1059 | 60 / 60 / 60 | 60 / 60 / 60 | 60 / 60 / 60 | - | - | - |
| TH-I04 G-031f711eee31042e | GP-122cb1171c2cd38c | 2026-12-01 | 1665 | 11 / 2 | 60 / 60 | 11 / 2 | - | - | - |
| TH-I04 G-0dbd342b12c6bdf0 | GP-655319dc64c436fb | 2026-12-01 | 1343 | 60 / 60 / 60 / 60 | 60 / 60 / 60 / 60 | 60 / 60 / 60 / 60 | - | - | - |
| TH-I04 G-176215612b27066c | GP-c51e0a91ec050306 | 2026-12-01 | 1299 | 60 / 60 | 60 / 60 | 60 / 60 | - | - | - |
| TH-I04 G-17fdf1d0d6f9abaa | GP-40b8bcfb83f2608f | 2026-12-01 | 855 | 60 / 60 / 60 / 60 | 60 / 60 / 60 / 60 | 60 / 60 / 60 / 60 | - | - | - |
| TH-I04 G-21897bb93be92ee8 | GP-b2fd3ec9b73e32b9 | 2026-12-01 | 1678 | 10 / 19 | 60 / 60 | 10 / 19 | - | - | - |
| TH-I04 G-21d46f505856b9c2 | GP-2704212edc002996 | 2026-12-01 | 1382 | 60 / 60 | 60 / 60 | 60 / 60 | - | - | - |
| TH-I04 G-22fb1e3a18c0f952 | GP-d9c48a39e5b74724 | 2026-12-01 | 844 | 60 / 60 | 60 / 60 | 60 / 60 | - | - | - |
| TH-I04 G-3b4e0b11a9b70090 | GP-a9a4211d9cb67e62 | 2026-12-01 | 1714 | 9 / 18 | 60 / 60 | 9 / 18 | - | - | - |
| TH-I01 G-0352c8f29e379793 | GP-401ee50703c561ee | 2026-12-01 | 1673 | 22 / 24 / 22 | 60 / 60 / 60 | 22 / 24 / 22 | - | - | - |
| TH-I01 G-03992e8f60ac8a7a | GP-f6ad7829911a1df0 | 2026-12-01 | 849 | 60 / 60 | 60 / 60 | 60 / 60 | - | - | - |
| TH-I01 G-102c517c239e0ec4 | GP-04a60b9e62388e86 | 2026-12-01 | 528 | 60 / 60 / 60 | 60 / 60 / 60 | 60 / 60 / 60 | - | - | - |
| TH-I01 G-10c8bd40f41f77f2 | GP-4ab1923168505ed9 | 2026-12-01 | 943 | 60 / 60 | 60 / 60 | 60 / 60 | - | - | - |
| TH-I01 G-11be78273b66c358 | GP-232f45b8cf3ede90 | 2026-12-01 | 762 | 60 / 60 / 60 | 60 / 60 / 60 | 60 / 60 / 60 | - | - | - |
| TH-I01 G-11c2930f1e4a43be | GP-020764a08f1c76d6 | 2026-12-01 | 1035 | 60 / 60 | 60 / 60 | 60 / 60 | - | - | - |
| TH-I01 G-145406d3b7c38340 | GP-dbb6e20339e8e25a | 2026-12-01 | 914 | 60 / 60 | 60 / 60 | 60 / 60 | - | - | - |
| TH-I01 G-145406d3b7c38340 | GP-dc4fb269aa81052a | 2026-12-01 | 1583 | 36 / 40 | 60 / 60 | 36 / 40 | - | - | - |
| TH-I01 G-1a5c9b6430a19300 | GP-d0f0cf2504105826 | 2026-12-01 | 508 | 60 / 60 | 60 / 60 | 60 / 60 | - | - | - |

Summary (45 pool uses, 32 distinct pools, 106 conditions):

- 25 of 106 conditions, in 12 pool uses (8 distinct pools), get fewer ANN candidates than
  asked: as few as 2 instead of 60. Every exact query returned 60.
- ANN never returned more candidates than exact, and every ANN candidate was also an exact
  candidate (overlap = ANN count everywhere). So the ANN set is a truncated subset of the
  exact set.
- Of the 18 dev pool uses with a closing paper, the closing paper is in the pool in 5. Its
  chunks are among the ANN candidates in 3 and among the exact candidates in 4. The
  difference is TH-G06 "after" (GP-b1332dbbfa330d74): ANN returns 3 and 13 candidates and
  misses it; exact finds it. The stored eval-e5 result for TH-G06 "after" was computed on
  those 3 and 13 candidates.
- SY-G12 "after": the closing paper is in the pool, but none of its chunks is among the 60
  nearest by either method.
- Demo gaps with truncated candidates: TH-I06 G-031f711eee31042e (11/2),
  G-21897bb93be92ee8 (10/19), G-3691c373c7f23c7b (13/15), G-3b4e0b11a9b70090 (9/18; its
  verdict is OPEN); TH-I04 G-031f711eee31042e, G-21897bb93be92ee8, G-3b4e0b11a9b70090;
  TH-I01 G-0352c8f29e379793 (22/24/22) and G-145406d3b7c38340's widened pool
  GP-dc4fb269aa81052a (36/40; its verdict is OPEN).
- TH-G01 has no stored pool in that eval run.

## 3. E2 candidate discovery: ANN versus exact, recall@20

E2 candidate discovery for a closure pool does not use the vector index: it queries
OpenAlex, arXiv and Semantic Scholar, then ranks with the cross-encoder. The only E2 dense
step is snapshot retrieval. So this part follows the `eval-retrieval` protocol: each dev row
with a closing paper queries its domain snapshot with its gap quote, filtered to papers
available by the closing date, without the source paper. It is run once with the code's
dense step (HNSW with `iterative_scan = relaxed_order`) and once with an exact dense step;
BM25, fusion and reranking are unchanged. Recall@20: the closing paper ranks among the top
20 papers.

| Row | Status | Closing paper rank, ANN | rank, exact | Recall@20 ANN | Recall@20 exact | Dense candidates ANN / exact (limit 200) |
| --- | --- | --- | --- | --- | --- | --- |
| HA-G01 | closing paper not in snapshot | - | - | - | - | not queried |
| HA-G09 | closing paper not in snapshot | - | - | - | - | not queried |
| HA-G10 | closing paper not in snapshot | - | - | - | - | not queried |
| SY-G09 | closing paper not in snapshot | - | - | - | - | not queried |
| SY-G10 | no closing paper | - | - | - | - | not queried |
| SY-G11 | no closing paper | - | - | - | - | not queried |
| SY-G12 | closing paper not in snapshot | - | - | - | - | not queried |
| TH-G01 | closing paper not in snapshot | - | - | - | - | not queried |
| TH-G02 | ranked | 1 | 1 | yes | yes | 200 / 200 (overlap 200) |
| TH-G03 | closing paper not in snapshot | - | - | - | - | not queried |
| TH-G04 | no closing paper | - | - | - | - | not queried |
| TH-G05 | closing paper not in snapshot | - | - | - | - | not queried |
| TH-G06 | closing paper not in snapshot | - | - | - | - | not queried |

Only TH-G02 can be measured: for the other rows with a closing paper, that paper is not in
the domain snapshot, so neither method can retrieve it (a corpus limit, not an index one).
For TH-G02 both methods rank the closing paper first and return the same 200 dense
candidates. With `relaxed_order` the index scan keeps going until it has enough rows that
pass the filter, so snapshot retrieval did not show the truncation seen in pools; its order
is still approximate.

## 4. Decision rule (stated before the measurement; applied in section 5)

Adopt exact search for closure pools only if, on the pools in section 2, exact search
returns at least as many candidates as the ANN query in every pool, and finds the known
closing paper in at least as many pools.

Measured inputs for that rule: exact returned at least as many candidates in all 45 pool
uses (more in 12), and found the closing paper in 4 pool uses against 3 for ANN. Retrieval
stays as it is until the rule is applied and recorded in `docs/DECISIONS.md`. Snapshot
retrieval is outside this rule.

## 5. Applied: exact search for closure pools (D-188)

The rule in section 4 was met, so exact (filter-first) search was added behind the setting
`pool_search` (`GAPTRACE_POOL_SEARCH` = `exact` or `ann`; `ann` is the old query). Before
making it the default, one eval-e5 run on dev used exact mode (R-01M98MPQEG8ZDKGRY9P2H098D7)
and was compared with the last ANN run (R-01M8HQ0P08D1CX76DH2NS7YMDF). Both sides are scored
by the same eval code from the stored verdict details (`scripts/e5_before_after.py`; data in
`runs/eval/e5_before_after.json`).

**TH-G06 "before" was resumed after a provider error.** The eval-e5 run crashed on this
target, its last, on a client bug: a provider sent its error body as a JSON list. The bug is
a crash fix in D-188. With the fixed code and exact mode, that one target was then scored with
exactly one `verify-gap` call (run R-01M98RQC2XWSYFH8X5SRNCQWW8, 2026-12-07; 1 LLM call sent,
1 answered from the cache, no failure). It was not retried, and no other target and no
eval-e5 run was repeated. The open rows' date moved from 2026-11-29 to 2026-12-07 because
eval-e5 dates them today.

**n is tiny (19 headline runs, 9 of them "after" runs) and no row is HUMAN_VERIFIED (7 of 13
rows are AI_DRAFTED). These numbers cannot show that one method is better.**

| Row | Run | Gold | E5 ANN (before) | E5 exact (after) | Conditions before → after | Closing paper in top 20, before → after |
| --- | --- | --- | --- | --- | --- | --- |
| HA-G01 | after | PARTIALLY_ADDRESSED | UNDETERMINED | UNDETERMINED | U, UNMET → same | yes → yes |
| HA-G01 | before | OPEN | UNDETERMINED | UNDETERMINED | U, UNMET → same | - |
| HA-G09 | after | PARTIALLY_ADDRESSED | OPEN | OPEN | 3 UNMET → same | yes → yes |
| HA-G09 | before | OPEN | OPEN | OPEN | 3 UNMET → same | - |
| HA-G10 | after | PARTIALLY_ADDRESSED | UNDETERMINED | UNDETERMINED | UNMET, U, U → same | yes → yes |
| HA-G10 | before | OPEN | UNDETERMINED | UNDETERMINED | U, U, U → same | - |
| SY-G09 | after | PARTIALLY_ADDRESSED | UNDETERMINED | UNDETERMINED | U, UNMET → same | no → no |
| SY-G09 | before | OPEN | UNDETERMINED | UNDETERMINED | U, UNMET → same | - |
| SY-G10 | open | OPEN | PARTIALLY_ADDRESSED | PARTIALLY_ADDRESSED | U, PARTLY_MET, U → same | - (confidence 1, not headline) |
| SY-G11 | open | OPEN | UNDETERMINED | UNDETERMINED | U, U → same | - |
| SY-G12 | after | PARTIALLY_ADDRESSED | OPEN | OPEN | UNMET → same | no → no |
| SY-G12 | before | OPEN | OPEN | OPEN | UNMET → same | - |
| TH-G01 | after | PARTIALLY_ADDRESSED | UNDETERMINED | UNDETERMINED | none (source quote not found) | excluded: ineligible |
| TH-G01 | before | OPEN | UNDETERMINED | UNDETERMINED | none | excluded: ineligible |
| TH-G02 | after | PARTIALLY_ADDRESSED | OPEN | OPEN | 3 UNMET → same | no → no |
| TH-G02 | before | OPEN | OPEN | OPEN | 3 UNMET → same | - |
| TH-G03 | after | PARTIALLY_ADDRESSED | OPEN | OPEN | 3 UNMET → same | no → no |
| TH-G03 | before | OPEN | OPEN | OPEN | 3 UNMET → same | - |
| TH-G05 | after | PARTIALLY_ADDRESSED | UNDETERMINED | **OPEN** | U, U → UNMET, UNMET | no → no |
| TH-G05 | before | OPEN | UNDETERMINED | UNDETERMINED | U, UNMET → same | - |
| TH-G06 | after | PARTIALLY_ADDRESSED | UNDETERMINED | UNDETERMINED | U, U → same | no → no |
| TH-G06 | before | OPEN | UNDETERMINED | UNDETERMINED (resumed after a provider error) | U, U → same | - |

U = UNDETERMINED. Only TH-G05 "after" changed status. Its pool lost candidates on the ANN
path (23 and 6 instead of 60), so one condition had only 6 passages and the gap was
UNDETERMINED for coverage. With exact search both conditions had full coverage and were UNMET.
TH-G06 "after" and "before" no longer have a coverage blocker (3 and 2 passages before), but
their conditions stay UNDETERMINED because entailment is below PARTLY_MET.

| Headline metric (19 runs) | ANN (before) | Exact (after) |
| --- | --- | --- |
| Coverage (decided / runs) | 8/19 (42%) | 9/19 (47%) |
| Accuracy on decided | 4/8 (50%) | 4/9 (44%) |
| False closure | 0/0 (no CLOSED) | 0/0 (no CLOSED) |
| False PARTIAL (over gold-OPEN runs) | 0/10 | 0/10 |
| B3 closing-paper recall@20 | 3/9 (33%) | 3/9 (33%) |
| Quote verification | 0/0 (no quote cited) | 0/0 (no quote cited) |

The ANN column recomputed from stored details equals the stored ANN run's own headline
(19 runs, coverage 8/19, accuracy 4/8, false PARTIAL 0/10, recall@20 3/9).

UNDETERMINED reason codes (per UNDETERMINED condition, headline runs):

| Reason code | ANN (before) | Exact (after) |
| --- | ---: | ---: |
| entailment_below_partly | 13 | 15 |
| strength_not_applicable | 5 | 1 |
| no_supporting_evidence | 4 | 1 |
| coverage_full_text_papers:14<15 (HA-G10 before) | 1 | 1 |
| coverage_passages:K-658895f9c01647fe:2<8 (TH-G06 before) | 1 | 0 |
| coverage_passages:K-658895f9c01647fe:3<8 (TH-G06 after) | 1 | 0 |
| coverage_passages:K-de3f276c95ab3506:6<8 (TH-G05 after) | 1 | 0 |
| nli_only_no_extracted_evidence (TH-G06 before) | 1 | 0 |

**Veto check (rule fixed before the run), on all 10 gold-OPEN runs:**
- No false closure: none.
- False PARTIAL above 0 of 10: 0 of 10.
- A correct decided result became wrong: none. The four correct decided runs (HA-G09,
  SY-G12, TH-G02 and TH-G03 "before", all OPEN) are unchanged.

The veto did not apply, so `exact` is the default (D-188) and `ann` stays available.
Limit: accuracy on decided fell from 4/8 to 4/9. The newly decided TH-G05 "after" is OPEN
where gold says PARTIALLY_ADDRESSED.

### Demo prebuilds and replays in exact mode (2026-12-07)

Each idea was prebuilt once (`gaptrace prebuild`, as-of 2026-12-01). Then it was replayed
three times offline (`gaptrace run ... --offline`), each replay in a fresh process. Every
replay read all of its pool rankings from `pool_rankings` (D-186).

| Idea | Prebuild (real / its replay) | Fresh replays | Cache misses | Gaps with null status | Run time (s) | Rankings reused |
| --- | --- | --- | --- | --- | --- | --- |
| TH-I06 | R-01M98NP7X8RB222CY1W7R86GQ5 / R-01M98NW4M0RC49FWJMRN8JCH00 | R-01M98P6ZYYA6WBRG7SK6HC4R0K, R-01M98PBJBKFPA8JJMYGV45MT8Q, R-01M98PFV6GBKY4JGH4Z4XXNAJ9 | 0, 0, 0 | 0, 0, 0 | 143, 131, 167 | 18/18 each |
| TH-I04 | R-01M98PNHDMSN6NWKHXRABF6YVR / R-01M98PVFKTTY6A0T6EX6ETV7Q3 | R-01M98Q01WR1PZ8C1EA9E3S7C2N, R-01M98Q3TPZ1QSWZ1FP10S0PQVK, R-01M98Q7MVF3JW8RP8TNDM0JCV2 | 0, 0, 0 | 0, 0, 0 | 117, 118, 117 | 20/20 each |
| TH-I01 | R-01M98QBRYZ10NGMJ9W60AK7JWD / R-01M98QHDW0KAZ5N8SHZ43C6SXR | R-01M98QNFSR6X43SVMKEVNAEXDZ, R-01M98QSE8B6XVK2SA4TGE9M64S, R-01M98QXDV7VYXPP29B29WEZXD2 | 0, 0, 0 | 0, 0, 0 | 123, 124, 262 | 21/21 each |

Run time is the run's own started-to-finished time. The third TH-I01 replay was slower with
no GPU wait and no cache miss; the delay is spread over many steps (load on the laptop).

Verdict changes against the last real run of each idea before D-188 (all three replays give
the prebuild's verdicts; E6 claim labels are unchanged for all three ideas):

| Idea | Last real run before | Gap | Before | After | Why |
| --- | --- | --- | --- | --- | --- |
| TH-I06 | R-01M98196DSFVYNSEEKAHCC71XH | G-3b4e0b11a9b70090 | OPEN | UNDETERMINED | ANN gave 9 and 18 candidates; with 60, both conditions find weak support (entailment below PARTLY_MET), so the rules abstain instead of UNMET |
| TH-I04 | R-01M982DMYHJ0Z2BCD9M84PNCWG | G-3b4e0b11a9b70090 | OPEN | UNDETERMINED | same gap and cause as TH-I06 |
| TH-I04 | R-01M982DMYHJ0Z2BCD9M84PNCWG | G-17fdf1d0d6f9abaa | no verdict | UNDETERMINED | the earlier run hit the list-error bug fixed in D-188 |
| TH-I01 | R-01M981FEAHSM6ZCTV5CSHZC3PW | G-1a5c9b6430a19300 | no verdict | UNDETERMINED | the earlier run hit the KeyError fixed in D-186 |

No other gap changed. In particular, G-145406d3b7c38340 (TH-I01) stays OPEN with its widened
pool now searched exactly.
