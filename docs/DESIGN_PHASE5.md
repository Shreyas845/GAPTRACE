# Phase 5 design note: E6, E7, E8, API and UI (Addendum 6 A2)

Plan sources: PLAN.md sections 2 (engine matrix), 4 (contracts), 6 (evaluation); Addenda 1-6;
CLAUDE.md. Contracts stay at v1.0 (C1). Decisions D-161 to D-176 cover what the plan leaves open.

## Data flow

```
E1 IdeaProfile(claims, facets) ─┬─> E2 discover (COMPETITOR papers, snapshot, available_date <= as_of)
                                │        └─> E4 competitor quotes (verified EvidenceRecord, private)
                                ├─> E5 gaps + frozen conditions + GapVerdict on gap pools
                                │        (verified support quotes, ConditionAssessment)
                                ├─> E6 per claim ── ClaimAssessment (contract) + e6 details (internal)
                                ├─> E7 per idea ─── FeasibilityProfile per claim + e7 details (internal)
                                └─> E8 Report (sections, citation checks, wording lint) -> report.md, report.pdf
```

## E6 idea alignment (engines/e6_align)

- **Inputs:** the IdeaProfile claims; E2 COMPETITOR papers of the run with
  available_date <= as_of (unknown date: excluded and counted); their chunks and the E4
  competitor quotes; the E5 gaps with their verified source quotes, frozen conditions and
  latest verdicts.
- **Features (LLM, private, Groq or local only):** one `e6_anticipation` call per claim, over
  the top passages (reranked against the claim, E4-quoted chunks first). For each passage that
  addresses the claim it returns:
  - a verbatim quote;
  - `overlap` (full, partial or none);
  - the claim facets the passage covers;
  - `strength` (DEMONSTRATED, CLAIMED or PROPOSED).

  The same call returns, for each verified gap, a link (`direct`, `enabling` or `none`) with
  the condition IDs. Every quote is verified against the canonical text (the E4 matcher);
  unverified quotes are dropped and counted. NLI entailment of the quote sentence against the
  claim is a further feature, used by the `e6-rules-2` gate.
- **Second opinion (`e6-rules-2`, D-183; private):** for each quote that would make the claim
  ANTICIPATED (at most 2 per claim, highest entailment first), one `e6_second_opinion` call
  sees the claim, its facets and the quoted passage and answers `full`, `partial` or `none`.
  It is the same Groq model with a narrower prompt, because private calls cannot use another
  provider.
- **Rule (engines/e6_align/rules.py, `e6-rules-2` since D-183, thresholds in config):**
  - **ANTICIPATED:** one paper has a verified quote with overlap `full`, strength
    DEMONSTRATED or CLAIMED (a caption quote counts as CLAIMED), all of the claim's facets
    covered, NLI entailment >= 0.80 (E5's `met_entailment`) and a second opinion of `full`,
    and coverage is adequate. A quote that fails the NLI gate or the second opinion makes the
    claim PARTIALLY_ANTICIPATED, with the reason (`entailment_below_anticipated`,
    `second_opinion_disagreement` or `second_opinion_missing`).
  - **PARTIALLY_ANTICIPATED:** a verified quote with overlap `full` or `partial` that covers
    at least one facet.
  - **NONE_FOUND_IN_SCOPE:** no qualifying quote, with adequate coverage (at least 5
    candidate papers, at least 2 with full text, and the extraction succeeded).
  - **UNDETERMINED:** otherwise (no evidence, too little coverage, or an extraction failure).
    It is never NOVEL.
  - **Gap alignment:** DIRECT when a `direct` link names a frozen condition of the gap;
    ENABLING when there is an `enabling` link; else NONE_FOUND.
  - **Gap outcome:** GROUNDED when an aligned gap is OPEN or PARTIALLY_ADDRESSED;
    TARGETS_ADDRESSED_PROBLEM when it is CLOSED; else UNANCHORED (an UNDETERMINED or
    incomplete gap does not anchor a claim; the reason is shown).
- **Outputs:**
  - the `ClaimAssessment` contract record (UNDETERMINED is written as NONE_FOUND_IN_SCOPE with
    `search_scope` starting "UNDETERMINED:", per D-163);
  - an internal append-only `assessment_details` row with the label, reason codes, features
    and cited evidence IDs;
  - new verified EvidenceRecords.

## E7 feasibility (engines/e7_feasibility)

- **Inputs:** the IdeaProfile, the verified E4 and E5 quotes of the run, and measured local
  facts. The hardware measurement covers GPU name, VRAM, system RAM and free disk; it is read
  once per run, injectable in tests, with the target laptop as an RTX A2000 8 GB / 32 GB RAM.
- **Loop (capped at 2 LLM rounds per idea, private):** the LLM proposes items for the
  dimensions data, compute, methods, time and risk. Each item carries a label (FACT,
  CONCLUSION or HYPOTHESIS) and a source: a passage ID from the quotes given, a measurement
  key, or the FACT IDs a CONCLUSION rests on.
  - A deterministic validator keeps a FACT only with a verified quote or a measured number.
    It keeps a CONCLUSION only when every fact it cites was kept.
  - Everything else is relabelled HYPOTHESIS, with a reason.
  - Round 2 sends the rejected items back once, with the reasons.
  - A deterministic compute rule turns a sourced parameter count into weight memory at 16,
    8 and 4 bits, and compares it with the measured VRAM.
- **Outputs:**
  - a `FeasibilityProfile` per claim. The rating of each dimension is a label of how it is
    supported (SUPPORTED_BY_FACTS, HYPOTHESIS_ONLY or NOT_ASSESSED) plus a templated
    rationale. There is no composite score.
  - the items, kept in `assessment_details`.
  - hypotheses are always shown as hypotheses.

## E8 report (engines/e8_report)

- **Inputs:** the run's records.
- **Templating:** Python templates only, with no free text from the LLM.
- **Sections:**
  1. idea summary (E1 claims);
  2. landscape (E3 counts);
  3. gap verdicts with conditions, states, reason codes and verified quotes with offsets,
     pool ID and coverage;
  4. alignment (E6 label, reasons and quotes);
  5. feasibility (E7 items by label);
  6. limits and unverified items: incomplete gaps, UNDETERMINED reasons, dropped quotes,
     search coverage, and the evaluation basis (dev rows, HUMAN_VERIFIED count, AI_DRAFTED
     count, confidence).
- **Checks before export:**
  - every cited quote is verified;
  - no record is a stub (its producer ends in `-stub`) or a mock;
  - the wording linter passes (no "novel", "proven" or "first"; "open gap" only beside OPEN).
- **Export:** Markdown, plus PDF through PyMuPDF's Story renderer (already a dependency). A
  failed check refuses the export and lists the reasons.

## API and UI (api/, D-161, D-162)

- FastAPI (`gaptrace serve`, which binds 127.0.0.1 only), with these routes:
  - `POST /api/runs` takes the idea text or a dev idea ID, the as-of date, snapshot, profile
    and mode (`real` or `offline`);
  - `GET /api/runs/{job}` returns the stage, heartbeat time, elapsed time, call counts and
    the last log lines;
  - `GET /api/runs/{job}/report`;
  - `GET /api/runs/{job}/export/{md|pdf}`;
  - `GET /` serves the static page.
- Jobs run one at a time in a worker thread, stream the graph node by node, write a
  heartbeat file every 5 s and stop at the next node boundary after the timeout.

## Demo support

- `gaptrace prebuild` runs prebuild-pools, then a full real run, which fills the LLM cache,
  the pools and the verdicts.
- `--offline` means:
  - the LLM answers from the cache only;
  - HTTP is not used;
  - missing pools make the gap incomplete.

## Every place an LLM is used (all features; rules decide)

| Where | Prompt | Sensitivity | Providers |
| --- | --- | --- | --- |
| E1 formalize | e1_formalize | private | Groq, Ollama (if enabled) |
| E4 gap sources | e4_gap_source | public | Groq, Gemini, OpenRouter |
| E4 competitors | e4_competitor | private | Groq, Ollama |
| E5 conditions + critic | e5_conditions, e5_condition_critic | public | Groq, Gemini, OpenRouter |
| E5 closure extraction | e4_closure_batch | public | Groq, Gemini, OpenRouter |
| E5 second opinion | e5_second_opinion | public | OpenRouter, Gemini, Groq (not the extractor's provider) |
| E6 anticipation + gap links | e6_anticipation | private | Groq, Ollama |
| E6 second opinion | e6_second_opinion | private | Groq, Ollama |
| E7 feasibility items | e7_feasibility | private | Groq, Ollama |
| B2 baseline (eval only) | b2_status | public | any |

NLI (local cross-encoder) is used in E5 and E6 as a feature. The embedder and reranker are local.
