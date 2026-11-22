# Decisions, assumptions and simplifications (justify these to your professor)

1. **Base paper = Zhang et al. 2023 (J. Informetrics).** It recognises *future-work* sentences, which are related to but
   not the same as *gap-claims*. We extend recognition to gap-claims and add citation-based resolution tracking.
   Do not describe this as a replication.
2. **Sentence-level extraction first.** The spec leaves sentence-level vs span-level (BIO) open. Decide after the pilot
   annotation: if gap-claims are often sub-sentence spans, switch Stage 2 to a token classifier. Not built.
3. **No spaCy model.** Sentence splitting is regex-based with abbreviation protection (no model download). Swap in spaCy
   if segmentation quality on real papers is poor.
4. **In-memory retrieval index instead of ChromaDB.** A few hundred passages per claim does not need a vector DB.
   The retriever's dense backend is pluggable (`SentenceTransformerEmbedder`); default offline fallback is TF-IDF cosine.
   The cross-encoder reranker is optional (`CrossEncoderReranker`); without it, BM25 + dense scores are fused.
5. **Retrieval source.** Semantic Scholar `contexts` (citation sentences) are the primary evidence, then abstract
   sentences. Full-text passages are supported but not fetched automatically. Abstract-only evidence is flagged in the
   output because caveats that decide the label are usually missing from abstracts.
6. **Triple construction.** `context` = best retrieved citation context; `citing_claim` = best other retrieved passage from
   the same citing paper (we do not run a separate claim extractor on citing papers).
7. **SUPERSEDED by #15 (rules now in #35).** **Polarity inversion** (absence claim): REFUTE→Closed, SUPPORT→Still Open, EXTEND/QUALIFY→Partially Addressed.
8. **SUPERSEDED by #15 (rules now in #35).** **Aggregation rule.** One confident REFUTE is enough for Closed (`closed_min_votes=1`, configurable). This is a design
   choice; raise it and report the effect if Closed precision is poor.
9. **PARTLY SUPERSEDED by #15 and #35: the status is now named Undetermined and is assigned by the #35 rules; the
   evidence-id rule still holds (`verdict.enforce_evidence`).** **Uncertain** is assigned when no item reaches `tau` or no item engages; there is no default bucket. A non-Uncertain verdict
   with no evidence id is rejected in code (`verdict.aggregate`).
10. **Temporal encoding.** sin/cos of the date gap in months, added to the token embeddings through a learnable gate (init 0.1),
    following TACV's idea. Whether it helps is an empirical question — train with and without and report both.
11. **PARTLY SUPERSEDED by #15 and #42: defined on the old three-status scale; `evaluation.py` has not been updated to
    the four statuses.** **Ordinal metric.** Simple closeness score (1 − |d|/2) and ordinal MAE rather than Amigó's CEM. Uncertain is scored
    separately (coverage first, then accuracy on confident predictions).
12. **Class imbalance.** Citation-intent data is extremely skewed (scite reports ~0.8% "contrasting"), so relation triples are
    sampled with cue words to find rare classes plus a random slice (`relations.targeted_sample`). The cues only prioritise
    human review; they are never used as labels.
13. **SUPERSEDED by #27 (field names live-verified on 2026-11-02).** **Semantic Scholar client was not live-tested** (no internet in the build environment). Verify field names on first use.
14. **Not built:** GAT aggregation across citing papers (stretch scope), span-level BIO tagger, Background/Own-claim auxiliary head.

## Phase 1 prototype (GapTrace, 2026-11-02)

15. **Status rules changed (GapTrace correction 3).** Statuses are Open / Partially Addressed / Resolved / Undetermined.
    Relation labels are evidence features only. #7 (polarity inversion as a direct mapping) and #8 (one REFUTE => Closed)
    are **superseded**. `verdict.py` still implements them and is not used by Phase 1; it must be rewritten for
    condition-level verification. *(Partly superseded by #35: the condition-level functions now exist in `verdict.py`;
    the old mapping remains only for `pipeline.py`.)*
16. **Phase 1 does no verification.** Every gap is reported `Undetermined`, with `status_reason` saying either "no
    candidate evidence retrieved" or "candidate evidence retrieved but not verified". Phase 1 never outputs Open.
17. **SUPERSEDED by #28 for Phase 1 (the typed cues replace `labeling.GAP_PATTERNS`; the "rule-based baseline" label and
    the no-checkpoint fallback still hold).** **Gap extraction = rule-based baseline.** No trained gap-claim checkpoint exists in the repo (`runs/gapclaim/` with
    `meta.json` + `config.json`), so Phase 1 uses the first matching regex cue from `labeling.GAP_PATTERNS` and labels the
    extractor "rule-based baseline". If a checkpoint appears, `phase1` uses it automatically and says so. The regex runs
    on every ingested sentence, including the `other` section (method text, captions), without a section filter, so
    expected false positives include cues like "ignore" used in a method description. Each gap is a HYPOTHESIS.
18. **SUPERSEDED by #28 for Phase 1 (`labeling.GAP_TYPE_GUESS` is still used by the labeling bootstrap).**
    **Explicit/implicit guess** is a fixed per-pattern mapping (`labeling.GAP_TYPE_GUESS`): absence-of-work cues
    (no prior work, has not been studied, remains unexplored, to our knowledge ... first, little attention, few studies) =
    explicit; limitation cues (fail to handle, lack of a systematic ..., neglect/overlook/ignore, remains challenging) =
    implicit. It is a guess for triage, not a label.
19. **Ligature expansion in ingestion.** PDF fonts encode fi/fl/ff as single glyphs (U+FB01 etc.). Without expanding
    them, "ﬁrst" and "fails" never match the cues (50 ﬁ in the Shortformer PDF alone). `ingestion` now maps U+FB00–FB06 to
    ASCII. Hyphenation splits like "ini tially" remain.
20. **Source date = arXiv v1 published date** (earliest public version). Semantic Scholar's publicationDate is often a
    later venue date (Shortformer: arXiv 2020-12-31, S2 2021-01-01). For a local PDF: `--date`, else S2.
21. **s2client fixes re-implemented here.** The copy in gapverify.zip did not have the fixes from the earlier live
    check. Re-implemented: 1000 items per page, paging through all citations (the API returns newest first);
    future publicationDates capped to today and flagged `date_suspect`; year-only dates (Jan 1 guess) flagged
    `date_suspect`, and dropped if in the source's own year (cannot tell if after); results sorted contexts-first (#contexts
    desc, influential first, date); retry also on dropped connections; filter counts in `last_stats`.
22. **"Published after"** = citer date strictly later than the source date. Citers dated on/before the source (which
    must be date errors, since they cite it) are excluded and counted (`excluded_not_after`), not silently kept.
23. **PARTLY SUPERSEDED by #30: the lexical floor was replaced; the pooled index, the tiering and k = 5 still hold.**
    **Pooled retrieval for Phase 1** (`retrieval.PooledIndex`). `HybridRetriever` min-max normalises scores *inside each
    citing paper*, so every citer's best sentence scores ~1 and scores cannot be compared across citers. Phase 1 builds one
    BM25 + TF-IDF index over all passages of all later citers, queried per gap. Tiered: citation contexts first, then
    abstract sentences. Lexical floor: BM25 > 0 and >= 2 shared non-stopword terms (not tuned). k = 5 per gap.
    **"Has candidate evidence" only means a passage passed this floor; it does not mean the passage addresses the gap.**
    TF-IDF stands in for the dense model (sentence-transformers not installed).
24. **Abstract-only flag**: per evidence item (`abstract_only` = passage came from an abstract) and per gap
    (`abstract_only_evidence` = all its items are abstract sentences).
25. **Provenance + versioning schema.** New tables `runs`, `papers` (role source|citer), `gaps`; `evidence` gains
    `version, run_id, source, retrieved_at, step, recorded_at, payload` (added by ALTER on old DBs). Rows are only
    appended; `version` = previous max for the same key + 1. `retrieved_at` = when the API was actually called (from the
    cache timestamp), not when the run read it. `api_cache` is now INSERT OR IGNORE (first response wins, never
    overwritten). Source PDF sha256 is stored. `phase1.json` is the latest run; `phase1.<run_id>.json` keeps every run.
    Open item: `set_relation()` still UPDATEs in place (pipeline.py only); change to append when E5 is built.
26. **Test change.** `test_parse_arxiv_feed` now expects the new `primary_category` field. No test split or ground truth
    was touched.
27. **First live runs (2026-11-02, no S2_API_KEY).** Papers were picked by S2 citationCount queried that day (all cs.CL
    primary, pre-2024): 2012.15832 Shortformer (104), 2203.05115 Internet-augmented LMs (191), 2010.06032 Gendered
    Correlations (323). The S2 citations endpoint accepted `limit=1000` with the CIT_FIELDS above (field names now
    live-verified, closing #13). Fetched counts equalled citationCount for all three. Kept-after-source: 99 / 177 / 316;
    `date_suspect` among kept: 8 / 15 / 49. The unauthenticated pool returned 429 for >6 min before succeeding; get a key.
    **The rule-based extractor found 1 / 1 / 0 gap candidates.** Ingestion kept ~95% of pre-reference words, so the
    bottleneck is the cue list: it has no cues for limitation or future-work sentences. Not fixed here (would change the
    labeling bootstrap); decide before relying on Phase 1 counts.

## Typed cues (2026-11-02, second pass)

28. **Typed cues in `prototype/gapcues.py`, used only by Phase 1.** `labeling.py` (the labeling bootstrap) is unchanged.
    Types, checked in priority order: `absence` (no prior work; to our knowledge; has not been / is yet to be
    explored|studied|...; remains unexplored|unclear|an open question; it is unclear; little attention / received little
    attention; few studies (not "a few"); lack of), `existing_method_limitation` (prior-work subject: existing / prior /
    previous / most / current / conventional / traditional / earlier / state-of-the-art + up to 3 words + methods|models|
    approaches|..., or "X et al." — followed within 80 characters in the same clause by fail / ignore / overlook /
    neglect / assume / struggle / limited / cannot / unable; or "limitations of existing ..."), and
    `own_limitation_or_future_work` (limitation(s); future work|research|directions; we leave ... for future work).
    Own items are stored, given evidence, and reported in `own_limitations_or_future_work`, but **never counted as gaps**.
    explicit/implicit guess: absence = explicit, existing_method_limitation = implicit, own = not_applicable.
    Supersedes #17–#18 for Phase 1. The extractor is still labelled "rule-based baseline".
29. **Section rule.** `existing_method_limitation` counts only in introduction, related_work, discussion, limitations,
    conclusion. Method / experiments / other / abstract text never counts. Ingestion folds "Limitations" and "Discussion and
    conclusion" into `conclusion`; a standalone "Discussion" heading is tagged `other` by ingestion, so it is excluded
    (conservative). Absence and own cues are not section-restricted, so absence claims in `other` sections still count.
30. **Evidence rule (replaces the #23 floor).** Query = gap sentence with all cue spans removed. Terms = content words
    (sklearn English stopwords removed, length >= 3, light plural folding: -ies→-y, -s dropped) minus the generic
    research stoplist below. A passage is candidate evidence if it shares **>= 2 terms** with the query, or **1 rare term
    from the key phrase**. Rare = appears in <= 1% of all pooled passages (minimum 1). Key phrase = the clause after the
    cue (up to 12 words); if that has no content words, the clause before the cue; else the whole query. Each evidence
    item records `match_rule` and `matched_terms`. Generic research stoplist (137 words):
    able, achieve, achieved, address, addressed, analysis, analyze, approach, area, art, aspect, attempt, attention, based, best, case, challenge, consider, considered, current, data, dataset, deep, demonstrate, demonstrated, different, domain, effective, effectively, effort, evaluate, evaluated, evaluation, examine, examined, example, existing, exploration, explore, explored, exploring, fail, failed, field, first, framework, general, given, important, improve, improved, improvement, introduce, introduced, investigate, investigated, issue, knowledge, lack, language, large, learning, limitation, limited, little, llm, lm, machine, make, making, method, methodology, model, modeling, modelling, neural, new, nlp, novel, obtain, obtained, open, paper, perform, performance, performed, plm, present, presented, previous, prior, problem, propose, proposed, question, recent, recently, remain, remains, research, researcher, result, set, setting, show, showed, shown, significant, small, something, specific, state, studied, studies, study, studying, system, task, technique, test, tested, text, thing, train, trained, training, unclear, unexplored, usage, use, used, using, various, way, well, work, worked.
    **Known weakness:** with no POS tagger, the key phrase is a clause, not a noun phrase. The rare-term path can then
    accept ordinary English words. Seen on 2203.05115:gap:74, whose evidence rests on "turn" and "arbitrary".
31. **Second live run + manual reading (qualitative only).** Typed cues found 0 / 3 / 0 prior-work gaps
    (Shortformer / Internet-augmented LMs / Gendered Correlations) plus 0 / 3 / 4 own-limitation items. The old
    Shortformer false positive ("we ignore all outputs") is gone. Missed real claims follow patterns outside the
    specified verb list: "existing transformers do not always effectively use them", "All of these studies require
    bias to be defined prior to model inspection, which does not allow ...", "They present results only for BERT".
    Not added (the verb list was specified).
    Replacement candidates were found by searching arXiv cs.CL (2019–2023) for absence phrases in abstracts, checking S2
    citationCount (30–500), downloading 33 PDFs into a scratch folder, and running the cues on intro / related-work.
    **Caveat:** choosing papers because the cues fire on them biases any later evaluation of the extractor. Do not use
    these papers to measure extractor recall. Papers were not switched without the user's OK.

## Phase 2 prototype (2026-11-02)

32. **Paper swap (user decision).** Shortformer and Gendered Correlations were replaced by 2112.02714 (CLASSIC, 69
    citations) and 2305.16797 (calibration for stress/depression, 101). Internet-augmented LMs was kept; gap:146 is a
    known false positive, recorded in `runs/internet_augmented_lm/review.json` and excluded in Phase 2. `phase1.json`
    is not modified. No further cue tuning. 2301.07779 was not needed: both new runs succeeded.
33. **Closure conditions.** One per prior-work gap: "A later study shows that <positive statement>". The positive
    statement is made by fixed regex rewrites of the gap sentence (`prototype/phase2.py` FLIPS): negations flipped,
    "no prior work" → "work", "little attention" → "substantial attention", limitation verbs flipped, prior-work
    adjectives → "newer", citations and leading discourse markers stripped. Cosmetic rewrites alone (e.g. removing "to our
    knowledge") do not count as the template applying. If no rule applies, the condition is not scored and the gap is
    Undetermined. All conditions are marked "auto-drafted, unreviewed" (HYPOTHESIS). Two template bugs found by
    reading the first run were fixed ("only few" → "only many"; leading "In addition,"/"Also,").
34. **PARTLY CORRECTED by #41: "needs `sentencepiece` + `protobuf`" turned out to be false for the current stack.**
    **NLI scoring.** `cross-encoder/nli-deberta-v3-small` (Hugging Face, used as downloaded, label order read from the
    model config; fallback `cross-encoder/nli-MiniLM2-L6-H768`). Needs `sentencepiece` + `protobuf`. Each evidence
    passage is the premise for two hypotheses: the positive statement (does it show closure?) and the restated gap (does
    it say the gap still holds?). All three probabilities are kept and appended to the store (`derived`, kind
    `nli_score`) with model name and revision. Max 256 tokens.
35. **Condition status rules** (`verdict.condition_status`, thresholds in config, set by hand, not tuned):
    only passages dated strictly after the source count; confidence = probability × 0.8 if `date_suspect`;
    Resolved if confidence ≥ 0.80; Partially Addressed if ≥ 0.50; Open only if a passage restates the gap with
    confidence ≥ 0.80 AND itself carries an absence/limitation cue (the "restates it as still unsolved" requirement);
    Resolved-level and Open-level evidence together → Undetermined (conflict); anything else → Undetermined. The old
    hard rule is kept (`enforce_evidence`): a non-Undetermined status without an evidence id becomes Undetermined.
    Abstract-only and date-suspect support are flagged. Gap status = `aggregate_conditions` (all Resolved → Resolved; any
    Resolved/Partial → Partially Addressed; all Open → Open; else Undetermined). The old `aggregate()` mapping is left
    in place only because `pipeline.py` and its tests use it.
36. **SUPERSEDED by #37 and #38 (the proposed fix was built).** **Known flaw found by reading verdicts** (docs/PROTOTYPE_NOTES.md): both Resolved verdicts rest on citation
    contexts that name the source paper's own first author, i.e. they describe the source, not a later study. The rule
    is satisfied, but the verdict is wrong. Fix proposed, not built: exclude self-describing passages from
    Resolved/Partial support. Reports are regenerated on each run; `phase2.<run_id>.json` keeps every run.
37. **Source-description filter (user rule).** A passage that names the source's first author (surname as a whole,
    case-sensitive word, which covers "X et al."), the full title (whole words, titles of 3+ words), or the system name
    before the title's colon (one word, 4+ characters, e.g. "CLASSIC") is tagged `describes_source`. It can never support
    Resolved or Partially Addressed. It may still support Open and is shown in reports as "describes the source paper".
    Author names come from arXiv metadata, fetched by `corpus.fetch_authors` and stored with provenance (`derived`, kind
    `source_metadata`), never from memory. If the lookup fails, the failure is recorded and only the title is used.
    Known risks: a different paper by the same first author is also flagged (seen: "Ilias et al. (2024)"), and
    paraphrases ("the authors of [9]") are missed. A first title-match version used substring matching, so the title
    "Source" matched inside "low-resource". A test caught it, and it now matches whole words only.
38. **Closure evidence = the citing paper's own claim (user rule).** Only abstract sentences count toward
    Resolved/Partially Addressed, and only those that (a) do not describe the source, (b) contain no citation marker
    (`[n]`, a parenthesis with a year, "et al"), and (c) do not open by describing other work ("Previous/Prior/Existing/
    Recent … work|studies|methods …"). Citation contexts cite the source by construction, so they are context only.
    `verdict.condition_status` takes `closure_eligible` per item. Every passage still counts toward Open.
    Thresholds unchanged (0.80 / 0.50 / 0.80 / ×0.8). Effect on the 3 papers: all 13 gaps Undetermined (see
    PROTOTYPE_NOTES.md). Phase 1 retrieval favours citation contexts (5 per gap), so few closure-eligible passages
    reach Phase 2. Retrieving abstract claims per gap is the obvious next step. Not built: development stopped here by
    user decision.

## Documentation and dependency update (2026-11-12, docs only: no code, tests, data, test split or ground truth changed)

39. **Workflow documentation rewritten.** README section 1 and CLAUDE.md now describe GapTrace as the eight-engine
    dependency graph: E2 and E3 in parallel, E4 per paper, E6 and E7 co-evolving in a capped loop, gates G1 (recall), G2
    (gap status) and G3 (valid and feasible), feedback loops, a versioned provenance-preserving evidence store, and the
    four statuses. The old five-stage linear description and the old status mapping are no longer shown as current. The
    old "Run order" became a roadmap labelled "nothing below has been run". Stale numbers (test counts, step counts)
    were removed; the README gives no test count. Round caps (G1 max 3, G2 targeted search max 2) are the working
    defaults from the 2026-11-01 baseline, to be tuned. The E6/E7 iteration cap and stopping criteria are **not yet
    defined**. None of the gates, loops or the orchestrator is built. Two source ambiguities were resolved by merging:
    the diagram draws G3 before E8, while the 2026-11-01 notes route failed baselines/ablations to E7 and prior art to
    E6 (the README states both); the diagram has no G1 diamond, so its "expand / refine corpus & queries" loop is
    documented as G1. "Every statement is labelled FACT, CONCLUSION or HYPOTHESIS" is documented as a rule for GapTrace
    outputs (the Phase 2 reports do it); the README itself is not labelled sentence by sentence.
40. **Engine types and E8 rules written down as fixed (team rules).** E1 is a classifier-based engine (hierarchical and
    multi-label classification, confidence, ambiguity detection), **not an agent**. The agentic parts are E5, E7 and the
    orchestrator only. E8 has **no combined or final opportunity score or formula**; it reports seven dimensions
    separately (gap validity and evidence strength; novelty and prior-art overlap; technical feasibility; expected
    performance improvement; data and compute; experimental testability; publication or patent potential). The E3
    saturation output is a multi-dimensional profile, never one score. The team workflow diagram tags E1 as an Agent and
    shows a "Final opportunity score" under E8; both are errors and were not copied. Changing any of this needs an
    explicit team decision and a new entry here. (This is consistent with correction 6 of 2026-11-01, which dropped the
    formula opportunity = gap x novelty x room.)
41. **Dependency audit.** Every package in the old `requirements.txt` is imported by the code (pymupdf, numpy,
    scikit-learn, rank_bm25, requests, torch, transformers, pytest). Pins now match the versions installed in the venv
    that ran the tests and the Phase 1/2 runs (Python 3.14.2): pymupdf 2.0, numpy 2.5.4, scikit-learn 1.9.1, rank-bm25
    0.2.2, requests 2.34.2, torch 2.15.0 (CPU build), transformers 5.22.1, pytest 9.2.0. Removed the old comment naming
    `anthropic`: nothing imports it (`llm.py` calls the API with `requests`). `sentence-transformers` is only a lazy,
    uninstalled code path in `retrieval.py`, so it moved to `requirements-planned.txt` (all lines commented out, so an
    accidental install installs nothing). `pytest` stays in `requirements.txt` although it is test-only.
    **`sentencepiece` and `protobuf` were removed from the install instructions.** #34 and the README said they were
    needed, but that was never tested. A probe with both modules blocked from importing gave identical token ids and
    identical NLI probabilities (max absolute difference 0.0, two sentence pairs, model loaded from the local cache,
    transformers 5.22.1). It was not a clean reinstall, and other `transformers` versions may need `sentencepiece` for
    DeBERTa-v3. No `pyproject.toml`, `Makefile` or `setup.cfg` exists. `notebooks/colab_train.ipynb` runs
    `pip install -r requirements.txt`; exact pins tested only on Python 3.14.2 may not resolve on Colab (notebook unchanged).
42. **Known documentation-versus-code mismatches left on purpose** (this update changed docs only): (a)
    `docs/ground_truth_template.csv` and `evaluation.load_ground_truth` still use the old labels Closed / Partially
    Addressed / Still Open. Changing only the template would make the loader reject it, so neither was touched. (b) The
    module docstrings of `verdict.py` and `pipeline.py` describe the old mapping, and the `retrieval.py` docstring
    mentions ChromaDB. (c) `relations.py` and `pipeline.py` do not yet follow the four-status rules. (d) `gapcues.py`
    counts novelty claims ("to our knowledge ... first") as absence gaps, while `docs/guideline.md` leaves novelty claims
    about artifacts as a team decision. Each needs a code or team decision before the next phase.

## Phase 2 output change (2026-11-13; output only: no status logic, thresholds or condition template changed)

43. **Score labels, blocked reasons and kept reports.** The single label `best_entail` misled a reader: since #38 it was
    the best score among closure-eligible passages only, so it printed 0.0 when no passage was eligible even though the
    NLI had scored a blocked passage 0.956 (calibration_stress gap:8). The CLI, `report.md` and `report.html` now give,
    per gap, `max_entail_all` (highest raw NLI entailment probability over every scored passage), `max_entail_eligible`
    (the same over closure-eligible passages; **"none" when there are none, never 0.0**) and eligible/total passage counts.
    Both maxima are raw probabilities, before the `date_suspect` penalty that the status rules apply. For every blocked
    passage whose entailment is at or above `partial_entail` (the config's lowest status threshold, used only to choose
    what to list), the output names every reason: "source-paper description", "citation context", and two labels for the
    other blocking rules ("abstract sentence citing other work", "abstract sentence describing other work"). The reasons
    come from `phase2.blocked_reasons`, which mirrors `closure_role` (a test asserts eligible <=> no reasons);
    `closure_role` still decides eligibility. The new fields (`max_entail_all`, `max_entail_eligible`, `n_eligible`,
    `n_total`, `n_scored`, `blocked_high_scores`, per passage `blocked_reasons`) are added to `phase2.json` and to the
    stored `condition_status` payloads; `verdict.py` is untouched, so the legacy keys `best_entail`, `best_restate` and
    `best_entail_ineligible` are still written to the JSON and SQLite (only the printed and report labels changed).
    Each run now also writes `report.<run_id>.md` and `.html`, which later runs never overwrite; `report.md` and
    `report.html` remain the latest copy. Runs made before this change have no kept report file (their
    `phase2.<run_id>.json` and SQLite rows are intact). Verified on classic, calibration_stress and
    internet_augmented_lm: 5 + 6 + 2 gaps, all Undetermined, identical to the previous run in status, condition text,
    passages, NLI scores and eligibility.
