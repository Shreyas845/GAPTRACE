# Proposal: idea snapshots and scope guards (not yet a DECISIONS.md entry)

Status: implemented behind settings that are off by default; needs Shreyas's approval before a
`DECISIONS.md` entry. Nothing here changes a rule, threshold, model pin or prompt used by E5 or
E6 labels, and no gold data was read.

## 1. Idea snapshots (`gaptrace build-idea-snapshot`)

An idea outside the prebuilt domains gets its own corpus snapshot:

1. E1 formalizes the idea text (the same prompt and client as a run).
2. Seed queries: E1's search queries, then one query per claim from its facets (claim text if it
   has no facets), deduplicated ignoring case and spacing, at most 6 (`plan_queries`). Fewer than
   4 distinct queries is reported, not padded.
3. The normal corpus build (`build_corpus`) runs with an ad-hoc `DomainSpec` named
   `idea-<sha256 of the idea text, 10 hex>`: OpenAlex and Semantic Scholar per yearly slice as
   before, plus arXiv search (one call per query over the whole window), deduplication, the
   embedding relevance filter, only papers with an abstract (`require_abstract`), at most
   `--limit` papers (60), open-access PDF download, parsing, chunking and embedding. Citation
   contexts are skipped. No gold row names an idea domain, so no gold paper is forced in.
4. A selected paper without parsed full text gets one abstract-only chunk (the closure-pool rule,
   `pool._abstract_chunk`), so its abstract is retrievable; quotes from it carry
   `abstract_only=True` and are capped at CLAIMED (D-167).
5. The manifest records `idea_snapshot`: queries, paper, full-text, abstract-only and no-text
   counts, discovery counts per source and providers disabled after HTTP 429.

`DomainSpec` gained `sources` (default OpenAlex and Semantic Scholar) and `require_abstract`
(default false), and `build_corpus` takes an optional spec, so domain snapshots from
`domains.yaml` build exactly as before.

## 2. Scope guards (`GAPTRACE_SCOPE_GUARDS=true`)

Both are deterministic rules over cross-encoder scores (`cross-encoder/ms-marco-MiniLM-L-6-v2`,
the model already used for ranking). Scores are features; they never assign a status or label.

**(a) Out-of-scope banner.** E6 now stores `closest_score` per claim: the best cross-encoder
score of the claim against any chunk of its closest paper (the value that already orders
closest work). If no claim reaches `scope_min_closeness` (default -6.5), the report header says
"Idea appears outside this snapshot's domain", and feasibility FACTs quoted from papers that are
not among the claims' closest work are hidden and listed under Limits.

**(b) Relevance filter.** Each E7 quote source's passage (its chunk) is scored against every
claim; the best claim counts. A FACT whose source scores below `fact_min_relevance` (default
-9.5) is hidden from the Feasibility section and listed under Limits with its score. The
dimension's rationale says how many facts were hidden after rating (the rating itself is the E7
rule's output and is not recomputed). Prompts are unchanged, so cached answers stay valid.

### Threshold calibration (`scripts/calibrate_scope_guards.py`, `runs/eval_scope/calibration.json`)

Measured on the latest real run of each idea with E6 output (9 runs, 31 claims; 6 are dev
gold ideas, in domain by construction) and on out-of-domain probe texts against the two NLP
snapshots used by those runs:

| Measure | Values |
| --- | --- |
| Best claim closeness per dev gold-idea run | -4.19 (TH-I03) to 6.37 (TH-I06) |
| Out-of-domain probes (breast cancer, crop yield, ammonia catalyst) x 2 snapshots | -9.63 to -8.93 |
| Typed ideas run earlier (not gold): crop disease, breast cancer, chest X-ray reports | -7.52, -8.56, -3.22 |

-6.5 sits about midway between the lowest in-domain run (-4.19) and the highest probe (-8.93).
The two typed ideas from other fields fall below it; the chest X-ray language-model idea does
not.

Cited E7 FACT sources (29 across the same runs) split into a cluster at the cross-encoder's
floor (12 sources, -11.19 to -10.63) and the rest (-8.25 to 2.85). -9.5 sits in that gap. The
floor cluster includes quotes that support compute facts (for example QLoRA memory figures)
whose passage does not address any claim; the filter hides those on purpose.

n is small, no score was tuned against gold labels, and the thresholds should be re-measured on
more runs before the guards are turned on by default.

## 3. Snapshot routing over the 5-domain registry (router-2; `run --auto-snapshot --domain`)

The first version (router-1) routed on E1's own `nlp`/`scm`/`other` label. It was replaced the
same day by `orchestration/routing.py` router-2, which uses the registry in
`data/snapshots/domains.yaml` (D1 scm and D2 nlp, measured; D3 healthcare_medical_ai,
D4 cybersecurity_ml and D5 iot_edge_smart_energy, unmeasured). The rule is fixed:

1. A UI or CLI override (`--domain`, the UI's Domain selector) is used as given: a registry
   domain, or `topic`.
2. Otherwise the separate prompt `e1_domain/v1` (engines/e1_idea/domain.py) labels the idea with
   one of the 5 domain names or `other`. A registry label with confidence >= 0.6 is used.
3. Otherwise the idea is embedded and compared with each domain's description and seed queries
   (cosine, the snapshot embedder). The best domain at >= 0.55 is used; below that the idea is
   `other`. The threshold was set by eye from probe ideas written for the check
   (`scripts/calibrate_router.py`), not from gold rows.
4. A domain keeps the requested snapshot if it has that domain, else uses its pinned snapshot
   (D1, D2), else its newest snapshot. A domain without a snapshot, and `other`, reuse or build
   this idea's topic snapshot (`idea-<hash>`; the UI shows "E2 topic corpus build").

`e1_formalize/v1` is unchanged, so cached E1 answers and offline replays of earlier runs stay
valid. Each report and UI result shows one banner line: "Domain: <label> (accuracy measured on
gold rows)", "Domain: <label> (UNMEASURED: no gold rows, no accuracy claim)" or "UNREHEARSED RUN
ON A NEW TOPIC SNAPSHOT: no gold rows, no accuracy claim". For unmeasured domains and topic
snapshots the dev-gold "Evaluation basis" line is replaced by "UNMEASURED DOMAIN: method is
general; accuracy measured only on the original 2 domains", followed by the snapshot's
full-text and abstract-only counts from its manifest. The decision is stored as
`snapshot_routing` in the run summary. Dev ideas, offline replays, stored-run replays and mock
runs are never routed.

## 4. Report label (`GAPTRACE_REPORT_LABEL`)

A non-empty setting is printed in bold above the run line of the report (and kept in the
report's run info as `notices`). It passes the wording linter like any generated line.
