# Proposal: per-claim E6 candidates (not applied; kept as a documented limitation)

Decision (Shreyas, 2026-12-07): this proposal is not applied. It stays as a documented limitation. The known anticipating papers were found 4/4 on the dev ideas, and the per-claim defect described below did not cost recall there.

Source: the discovery diagnosis on 2026-11-29 for the four dev ideas with a known
anticipating paper (TH-I01, TH-I02, TH-I04, TH-I05). It uses the stored `e6-rules-1` runs and
the paper records in the store. No rule, threshold or prompt was changed to make it.

## A correction first

The earlier finding said the known paper was "never among the COMPETITOR candidates (0/4)".
That was wrong. Run folders do not store `PaperRecord.json`, so `eval-e6` had no paper records,
and every "named", "among candidates" and "gap link" check came out false. `eval-e6` now loads
the papers a run refers to from the store, and reports any paper it cannot find (D-184).

## What the diagnosis shows

| Idea | Known paper | Where E2 found it | Position in the COMPETITOR list (E6 reads 1-8) | Named by E6 |
| --- | --- | --- | --- | --- |
| TH-I01 | Temporal Fusion Transformers (arXiv:1912.09363) | claim 1, paper rank 1; best chunk RRF rank 1 | 1 | yes, on all 4 claims |
| TH-I02 | A Deep Q-Network for the Beer Game (arXiv:1708.05924) | claim 1, paper rank 5; best chunk RRF rank 1 | 5 | yes, on 2 of 4 claims |
| TH-I04 | QLoRA (arXiv:2305.14314) | claim 1, paper rank 1; best chunk RRF rank 1 | 1 | no: every E6 call failed on quota (rules-1 run) |
| TH-I05 | AdaLoRA (arXiv:2303.10512) | claim 1, paper rank 2; best chunk RRF rank 1 | 2 | no: every E6 call failed on quota (rules-1 run) |

E2 retrieval and the COMPETITOR roles did not lose any of the four papers. The E1 queries are
listed in the diagnosis output. The two misses come from failed E6 calls, not from discovery.

The diagnosis did find a general defect. It did not cause these four misses, but it will
cause misses on ideas whose anticipating work matches a later claim.

1. **Every claim reads claim 1's papers.** `engines/e6_align._candidates` and
   `orchestration/graph._role_papers` (used for E4) take the first 8 unique COMPETITOR papers
   in role order. `engines/e2_corpus.discover` runs claim 1's search first, and one search
   returns up to 20 hits. In all four runs, the 8 candidates came from claim 1's search,
   except TH-I05, which had only 4 COMPETITOR papers in total. Claims 2 to 4 and the E1 queries
   never contribute a candidate, even when their own searches rank a different paper first.
2. **Few distinct papers.** Hits are chunks, so a few papers can fill the top 20. TH-I05 had 4
   unique COMPETITOR papers across 3 claim searches and 4 E1 queries, below
   `min_candidate_papers` = 5. Its claims can therefore never be NONE_FOUND_IN_SCOPE; they can
   only be UNDETERMINED. This is recorded here and not proposed: a fix would change E2
   retrieval, which other engines share.

## Proposed change (one general fix)

E6 picks each claim's candidates from that claim's own retrieval:

- Take the papers retrieved for the claim's own search, in paper-rank order.
- Then add papers from the E1 query searches, round-robin across the queries in paper-rank
  order, until `e4_papers_per_role` (8) is reached.
- Then add papers retrieved for the other claims, round-robin.

Each claim's coverage (candidate papers, full-text papers, undated, later than as_of) is
counted on its own candidates, so the NONE_FOUND_IN_SCOPE coverage check is per claim.

- **Where:** `engines/e6_align._candidates` gains a `claim_id`. It parses the origin from
  `PaperRole.reason` ("retrieved for claim CL-... at paper rank N" and
  "retrieved for E1 query '...' at paper rank N"). A cleaner option is two `PaperRole` fields
  (origin, rank), but that is a contract change with a schema bump, so the reason string is
  proposed. `discover()` writes that format, but no test covers it today, so the change
  adds one.
- **Not changed:** E4 keeps its 8 papers. E6 still puts E4-quoted passages first when they
  belong to the claim's candidates.
- **Cost:** no extra LLM calls. Each claim still gets at most `passages_per_claim` (12)
  passages in the same batches. More distinct papers are reranked and read, so local GPU time
  grows a little.
- **Versioning:** E6 engine 1.3.0. The labelling rules (`e6-rules-2`) are unchanged.
- **Effect on the dev ideas:** none on these four, whose known paper is found by claim 1.
  That is why no dev number is used to justify the change: it is a structural fix, not
  tuning.

## Test to add with the change

In `tests/unit/test_e6_engine.py`:

```python
def test_each_claim_reads_candidates_from_its_own_search_first() -> None:
    # Claim A's search ranks 10 papers, claim B's ranks 3 others, one E1 query ranks 1 more.
    roles = ([role(f"a{i}", f"retrieved for claim CL-A at paper rank {i}") for i in range(1, 11)]
             + [role(f"b{i}", f"retrieved for claim CL-B at paper rank {i}") for i in range(1, 4)]
             + [role("q1", "retrieved for E1 query 'x' at paper rank 1")])
    papers = {r.paper_id: make_paper(r.paper_id) for r in roles}
    assert _candidates(roles, papers, 8, claim_id="CL-B") == [
        "b1", "b2", "b3", "q1", "a1", "a2", "a3", "a4"]
    assert _candidates(roles, papers, 8, claim_id="CL-A")[:8] == [f"a{i}" for i in range(1, 9)]
    # Today's behaviour, for contrast: both claims get a1..a8 and never b1.
```

A second test runs `assess_claims` with two claims whose answers name different papers. It
checks that claim B's prompt contains claim B's passages, and that its coverage counts its own
candidates.
