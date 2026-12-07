# Proposal: deterministic offline replay of closure retrieval (not applied)

Status: proposal, 2026-12-07. Nothing here is implemented. It changes engine code, so it
needs Shreyas's approval and a DECISIONS entry.

## Finding

An offline replay of a prebuilt idea does not always reproduce the prebuilt run.

| Replay | Idea | What missed the LLM cache | Effect |
| --- | --- | --- | --- |
| R-01M987Q7GF4R5YDX5HRK9KJ6J4, R-01M9883XGFN8YM6CDPFK49CPJ2 (UI) | TH-I06 | `e4_closure_batch` for G-21897bb93be92ee8, then E7 | the gap has no verdict (NOT_YET_VERIFIED); E7 sees a different quote set and misses too |
| R-01M986VJW5C8QW96CFK0FVM4GV | TH-I04 | `e4_closure_batch` for G-21897bb93be92ee8 and G-17fdf1d0d6f9abaa, then E7 | 2 gaps without a verdict; feasibility all NOT_ASSESSED |
| R-01M986P6D7GM1H7KP9FP80YW2M | TH-I01 | none; pool step raised `KeyError: 'P-3947b44cbe778a39'` | G-1a5c9b6430a19300 has no verdict |

The CLI's cache-hit summary does not count `offline_cache` failures, so these runs looked
clean there. The job view's `llm_calls` does count them.

## Likely cause (not verified)

The pool's stored chunks are unchanged since 2026-11-28, so the input set is the same. The
passages sent to `e4_closure_batch` come from `pool_passages` (`engines/e2_corpus/pool.py`):
a dense query on the GPU embedding of each condition, then a GPU rerank sorted by
`(-score, chunk_id)` and cut at `k`. Small float differences between GPU runs can reorder
near-ties in the rerank, or move a chunk across the dense `LIMIT`, which changes the batch
prompt and so its cache key. The TH-I01 `KeyError` is a separate defect: a passage's paper
is not in `records`.

## Options

1. Store the ranked passage IDs (and scores) per pool, condition and as-of date when a pool
   is first read, and replay them. Exact, and it records what the run saw (CLAUDE.md 5.2
   rule 11).
2. Round rerank scores (for example to 4 decimals) before sorting, and sort the dense
   candidates by (rounded distance, chunk_id). Smaller change, but a rounding edge can still
   flip.
3. Count `offline_cache` failures in the `gaptrace run` summary. (`gaptrace prebuild`
   already exits with an error when its own replay has a miss; the later replays drifted
   after that check passed.)

Re-running `gaptrace prebuild` would refill the cache for this GPU state only, so it hides
the problem rather than fixing it.
