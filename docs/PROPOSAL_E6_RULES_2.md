# Proposal: `e6-rules-2` (not applied; awaiting approval)

Source: the two ANTICIPATED labels on TH-I06, a GAP_TARGETING dev idea (real run
R-01M8HTYAQNP9PV9YT6MM5QBASB, `e6-rules-1`, model groq/openai/gpt-oss-120b).

## The two cases

### Case A: CL-e795ca9139c04971

- **Claim (from E1):** "QLoRA not tested at 33B/65B scales due to expense".
- **Facets:** scale, expense, 33B, 65B.
- **Paper:** QLoRA: Efficient Finetuning of Quantized LLMs (P-579d3d4f53e48886), available
  2023-05-23, full text.
- **Quote (verified, chars 55320-55490):** "we did not establish that QLORA can match full
  16-bit finetuning performance at 33B and 65B scales. Due to the immense resource costs, we
  leave this study to future work."
- **LLM feature:** overlap `full`, strength CLAIMED, facets_covered [scale, expense, 33B, 65B].
- **NLI entailment** (quote sentence vs claim): 0.007.
- **Second opinion:** none. E6 has no second opinion.
- **Rule branch:** the `full` branch of `anticipation()`: overlap full, strength in
  {DEMONSTRATED, CLAIMED}, and every facet covered.
- **Diagnosis:**
  - The claim is a premise of the idea (a fact about QLoRA), not a contribution. E1 typed it
    as a claim, and E6 correctly finds that QLoRA states it.
  - The label is therefore wrong in kind: it says the premise is "anticipated".
  - This is an E1 defect first. A rule guard still helps, because the NLI score is near zero.

### Case B: CL-04941483f41bb434

- **Claim:** "controlled comparison of QLoRA vs full 16-bit fine-tuning across model sizes with
  same data, steps, evaluation".
- **Facets:** controlled experiment, model sizes, same data, evaluation.
- **Paper:** the same QLoRA paper.
- **Quote (verified, chars 25059-25316):** "we continue to test whether 4-bit QLORA can match
  16-bit LoRA at the 7B to 65B parameter scales. To this end, we finetune LLaMA 7B through 65B
  on two instruction following datasets, Alpaca and FLAN v2, and evaluate on the MMLU
  benchmark via 5-shot accuracy."
- **LLM feature:** overlap `full`, strength DEMONSTRATED, all four facets covered.
- **NLI entailment:** 0.980.
- **Second opinion:** none.
- **Rule branch:** the `full` branch.
- **Diagnosis:**
  - The quote compares QLoRA with 16-bit **LoRA**. The claim compares it with **full** 16-bit
    fine-tuning.
  - The LLM missed the difference, and so did NLI (lexical overlap).
  - The E1 facets leave out the baseline ("full 16-bit fine-tuning"), so facet coverage
    cannot catch it either.

## Does E6 have E5's guards?

| Guard in E5 | E5 (`e5-rules-3`) | E6 (`e6-rules-1`) |
| --- | --- | --- |
| Quote-level NLI gate | MET needs entailment >= 0.80 (`met_entailment`); PARTLY needs >= 0.50 | Entailment is computed and stored as a feature, **but no rule uses it** |
| Caption cap | Caption passages capped in the pool | **None**: passages are picked by rerank alone, at most 3 per paper |
| Second-opinion disagreement | MET needs a second opinion of `full` from another provider; "none" or "partial" blocks MET | **None** |

## Proposed change (`e6-rules-2`)

1. **NLI gate (reuses the frozen E5 value, no tuning).** ANTICIPATED needs the anticipating
   quote's entailment >= `met_entailment` (0.80). Below it, the label is PARTIALLY_ANTICIPATED
   with the reason `entailment_below_anticipated`. Case A is caught (0.007). Case B is not
   (0.980).
2. **Second opinion (private, so Groq or local only).** For each claim that would be
   ANTICIPATED, one extra private call asks whether the passage does what the claim says. It
   sees only the claim, its facets and the quoted passage, and returns `full`, `partial` or
   `none` with the difference named.
   - Only `full` keeps ANTICIPATED.
   - `partial` or `none` gives PARTIALLY_ANTICIPATED with `second_opinion_disagreement`.
   - A failed call gives PARTIALLY_ANTICIPATED with `second_opinion_missing`.

   Private calls cannot leave Groq or Ollama (D-174), so "another provider" is not
   available. The proposal is a second Groq model when one is pinned
   (`GAPTRACE_GROQ_SECOND_MODEL`, a new setting needing a decision entry), else the same model
   with this separate, narrower prompt. That is weaker than E5's cross-provider check, and
   the report would say so. The cost is at most one private call per ANTICIPATED claim. Case
   B is caught only if the second opinion names the LoRA-vs-full difference, which I have not
   tested.
3. **Caption cap in E6 passage picking.** The same cap E5 uses, for consistency. Neither case
   came from a caption, so this changes neither.
4. **Separate, E1:** a `premise` flag on extracted claims would keep Case A out of E6. That is
   a contract change (Claim gains a field, the schema version bumps), so it is listed and not
   proposed here.

No threshold is fitted to these two cases: 0.80 is E5's existing `met_entailment`.

## Tests to add with the change (from the two cases)

In `tests/unit/test_e6_rules.py`, the features copied from the run:

- `test_case_a_full_feature_with_near_zero_entailment_is_partial`: overlap full, CLAIMED, all
  facets, entailment 0.007, second opinion `full`. Expect PARTIALLY_ANTICIPATED with
  `entailment_below_anticipated`.
- `test_case_b_second_opinion_partial_blocks_anticipated`: overlap full, DEMONSTRATED, all
  facets, entailment 0.98, second opinion `partial`. Expect PARTIALLY_ANTICIPATED with
  `second_opinion_disagreement`.
- `test_missing_second_opinion_blocks_anticipated`: as Case B with the second opinion None.
  Expect PARTIALLY_ANTICIPATED with `second_opinion_missing`.
- `test_full_entailment_and_full_second_opinion_still_anticipate`: entailment 0.9, second
  opinion `full`. Expect ANTICIPATED; the current behaviour is kept for agreeing evidence.
- In `tests/unit/test_e6_engine.py`: the second-opinion call is private, is made only for
  would-be ANTICIPATED claims, and its failure never yields ANTICIPATED.

The E6 eval (D-177) would be rerun with the new rules and reported before and after.
