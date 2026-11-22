# Prototype notes: reading Phase 2 verdicts by hand (2026-11-02)

Qualitative only. These notes say where a verdict looked reasonable and where it did not, based on reading the gap
sentence, the auto-drafted condition and the evidence passages. Nothing here is a measurement, and there are no
percentages. Runs: `runs/internet_augmented_lm`, `runs/classic`, `runs/calibration_stress` (Phase 2 with
`cross-encoder/nli-deberta-v3-small`, default thresholds, never changed).

## Update after the source-description filter (final state)

**What fixed the wrong verdicts.** Two rules (DECISIONS #37–#38):
- A passage that names the source's first author (from arXiv metadata), its title, or its system name can no longer
  support Resolved or Partially Addressed. It is shown in the report as "describes the source paper", and it can
  still support Open.
- Closure evidence must be the citing paper's own claim, i.e. an abstract sentence that cites or describes no other
  work. Citation contexts are context only.

**Result, same thresholds:** all 13 gaps across the three papers are now **Undetermined**. No Resolved or Partially
Addressed verdict remains to re-read. The three earlier non-Undetermined verdicts (failure record below) are gone, and
each for the right reason:
- Internet-augmented gap:187: the deciding passage "Lazaridou et al. [10] utilized few-shot prompting…" is flagged as
  describing the source, and none of the 5 passages is closure-eligible.
- Calibration gap:8: "…Ilias et al. [9] compared different calibration techniques…" is flagged as describing the source,
  and none of the 5 passages is closure-eligible.
- CLASSIC gap:40: the garbled "BCL, which can avoid CF while Table 2…" passage is a citation context, so context only.

**I checked every passage flagged as describing the source.** Each one really does contain the surname (e.g. "similar
to Lazaridou et al. (2022)", "(Ke et al., 2021)", "(Ilias et al., 2023)"). One is over-broad: "Ilias et al. (2024)" is
a different paper by the same first author. It is a citation context anyway, so it would not have counted.

**What this leaves.** The filter is right to block these passages, but now almost nothing can count as closure
evidence. Phase 1 ranks citation contexts first and keeps 5 passages per gap, so most gaps have 0 closure-eligible
passages. The few eligible abstract sentences got ~0 entailment. Undetermined here means "no usable closure
evidence was retrieved". It does not mean the gaps are open, and it does not show that the filter is too strict. To
test closure properly, Phase 1 would need to retrieve the citing papers' own abstract claims per gap, not
citation contexts. Not built (development stopped here).

## Documented failure: the first Phase 2 run, before the filter

The rest of this file records the earlier verdicts as they were, for the record.

### The main problem: evidence that describes the source paper itself

Both **Resolved** verdicts rest on a citation context that names the **source paper's own first author**. Author lists
were checked on arXiv: Lazaridou is first author of 2203.05115, Ilias is first author of 2305.16797. Such a
passage (most likely) summarises what the source paper did. It is not a later study closing the gap. The NLI model
correctly finds that the passage entails "work has done X", because the source itself did X.
So the rule "confident entailment from a post-source-date passage => Resolved" is satisfied, but the verdict is wrong.
(Fixed later by the filter above.)

## Internet-augmented LMs (2203.05115): 2 gaps (gap:146 excluded as a known false positive)

- **gap:187 → Resolved: not reasonable.** Gap: "these tasks have not yet been tackled with LSLMs and few-shot
  prompting". The deciding passage (evidence 34, entailment 0.97): "Lazaridou et al. [10] utilized few-shot prompting on
  Gopher-280B…". That is the source paper being described, not a later study. Also, "these tasks" refers back to
  an earlier sentence the condition cannot see, so the condition was ill-defined from the start.
- **gap:74 → Undetermined: reasonable outcome.** All five passages were matched on the rare words "turn" / "arbitrary"
  ("in turn", "dialogue turns") and have nothing to do with the gap. NLI gave ~0 entailment, so the conservative
  outcome was right. The stricter evidence rule still lets these through (DECISIONS #30, known weakness).
- **gap:146: excluded** by manual review ("lack of reasoning abilities" is not a research gap).

## CLASSIC (2112.02714): 5 gaps

- **gap:40 → Partially Addressed: weakly supported.** Condition: "the problem of domain continual learning for ASC has
  been attempted". The deciding passage (evidence 63, entailment 0.69) is garbled: a sentence fragment run into a table
  caption ("BCL, which can avoid CF while Table 2: End-task macro-F1…"). It is about continual training across
  domains, so it is on topic. But it does not clearly state that a later study tackled domain continual learning for
  ASC. I would not trust this verdict without reading that paper.
- **gap:4 → Undetermined: reasonable outcome.** "this setting has not been studied before for ASC". Both passages are
  generic ("The paper [18] focuses on the topic of CL in the context of ASC tasks"), and both citers have suspect dates.
  The passage may well describe CLASSIC itself; NLI gave ~0, so nothing was concluded.
- **gap:37 → Undetermined: right outcome, wrong reason.** "Existing contrastive learning cannot do these" became the
  condition "newer contrastive learning can do these". "These" is unresolved, so no passage could ever satisfy it. The
  template should refuse sentences whose object is a bare pronoun.

## Calibration for stress/depression (2305.16797): 6 gaps

- **gap:8 → Resolved: not reasonable.** The deciding passage (evidence 77, entailment 0.96): "…Ilias et al. [9] compared
  different calibration techniques for transformer…". Ilias is the source's first author, so this most likely
  describes the source (or the same group's work). Also: an earlier Phase 2 run gave Partially Addressed for this gap.
  The status changed only because the template stopped keeping "In addition," at the start of the condition, which
  shows how sensitive these verdicts are to wording.
- **gap:36 → Undetermined: reasonable outcome, noisy route.** The condition kept a long "Although methods … have been
  introduced in many studies…" clause, because the template only trims a leading *While/Although* clause followed by
  "we/it/this". One passage that does discuss calibration methods (evidence 84) got contradiction 0.95 against this
  convoluted hypothesis. The condition, not the evidence, drove the score.
- **gap:55 → Undetermined: reasonable outcome.** Novelty claim ("the first study exploiting label smoothing…"). The
  passage that mentions label smoothing again names Ilias et al. (the source), and NLI gave ~0. Separately, the gap
  sentence has a second sentence glued on ("We contribute to the existing literature…") because a bullet character
  stopped the sentence splitter. That second sentence also leaked into the condition.

## Patterns worth acting on (no numbers)

1. Citation contexts mostly *describe* the cited paper. For "did a later study close this gap?" they are often the
   wrong kind of evidence, unless self-descriptions are filtered out (see the fix above).
2. Condition wording moves verdicts. Long or pronoun-laden gap sentences give hypotheses no passage can entail. They
   should be reviewed by a person before scoring (the reports mark every condition "auto-drafted, unreviewed").
3. The Open rule (restatement + unsolved cue) never fired. Evidence 73 ("Ilias et al. [6] flagged calibration as an
   overlooked requirement…") carries a cue but had ~0 restatement entailment against the long gap sentence.
4. Undetermined was the outcome for most gaps, mainly because the evidence was thin or irrelevant. That is the intended
   conservative behaviour, not a sign that the gaps are open.
