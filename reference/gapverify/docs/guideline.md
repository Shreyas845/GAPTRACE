# Gap-claim labeling guideline — DRAFT, you and your team must edit and own this

**Label 1 (gap-claim)**: a sentence in which the authors assert that something has NOT been done, does NOT work, or REMAINS
unsolved in existing research or methods.
- *Explicit*: states the absence directly ("no prior work…", "has not been studied", "remains unexplored").
- *Implicit*: implies the absence without a negation cue ("Most systems assume X; handling Y is left unexplored by these").

**Label 0**: everything else, including: plain future-work plans ("We will extend this to…"), descriptions of the paper's own
results, neutral background, limitations of the authors' OWN method (decide as a team — suggested: label 0).

## Examples (replace with real sentences from your corpus)
Positive: 
1. "To the best of our knowledge, no prior work has studied this problem for low-resource languages."
2. "Existing approaches fail to handle documents longer than a few thousand tokens."
3. "How such models behave under distribution shift remains an open question."
4. "Little attention has been paid to the evaluation of long-form summaries."
5. "These methods overlook the temporal structure of the data."
(add 5+ more)

Negative:
1. "In future work, we plan to apply our method to other domains."  (future work, not a gap)
2. "We train all models for 10 epochs with a batch size of 32."
3. "Smith et al. (2019) proposed a pointer network for summarization."
4. "Our model fails on sentences with nested negation."  (own limitation — team decision)
5. "We are the first to release this dataset."  (novelty claim about an artifact — team decision)
(add 5+ more, especially near-misses)

## Process
1. Both annotators label the same 50 sentences independently → run `labeling kappa`. Aim for kappa ≥ ~0.6; if lower, fix this
   document and relabel.
2. Write every disagreement-resolving rule down here.
3. Then label separately (a shared overlap of ~10% keeps agreement measurable).
