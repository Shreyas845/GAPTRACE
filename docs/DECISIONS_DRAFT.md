# Draft `docs/DECISIONS.md` entries and open proposals (awaiting Shreyas's approval)

Status: **DRAFT — not yet applied to `docs/DECISIONS.md`.** None of the items below modify `e5-rules-3`, its thresholds (`0.80` / `0.50`), `e6-rules-2`, gold CSVs, `data/gold/test/`, or `contracts/`.

---

## Draft `DECISIONS.md` entries

### D-189 (draft): 5-domain registry and domain labels (new vocabulary)

- **Context:** Previously `data/snapshots/domains.yaml` held only the 2 measured domains (`scm`, `nlp`), so any typed idea outside those areas (such as the evaluator's breast-cancer idea) was searched against the NLP snapshot. Expanding coverage required a registry of domain definitions, labels, and `measured` flags without altering the existing `scm` and `nlp` corpora.
- **Decision:** Expand `data/snapshots/domains.yaml` into a 5-domain registry with `id`, `label`, `description`, `measured`, `evidence_mode`, `target_size`, `arxiv_categories`, `sources`, `discovery_candidates`, `prefer_arxiv`, and optional `snapshot`:
  - Measured domains (`measured: true`): `D1` `scm` (*AI and ML methods in supply chain management*, pinned to `S-cf65e55767dd7a97`), `D2` `nlp` (*Retrieval-augmented and efficient language models*, pinned to `S-b52ec2bcfe23c873`). Their original labels, queries, and sources are unchanged.
  - Unmeasured domains (`measured: false`, no gold rows, no accuracy claims): `D3` `healthcare_medical_ai` (*Healthcare and medical AI*, 12 queries, `arxiv_categories: [eess.IV, cs.CV, cs.LG, eess.SP]`), `D4` `cybersecurity_ml` (*Machine learning for cybersecurity*, 10 queries, `arxiv_categories: [cs.CR, cs.LG]`), and `D5` `iot_edge_smart_energy` (*IoT, edge AI and smart energy*, 11 queries, `arxiv_categories: [cs.NI, eess.SY, cs.LG]`).
  - Report banners (`orchestration/routing.py`): `"Domain: <label> (accuracy measured on gold rows)"` for measured domains; `"Domain: <label> (UNMEASURED: no gold rows, no accuracy claim)"` for unmeasured domains; `"UNREHEARSED RUN ON A NEW TOPIC SNAPSHOT: no gold rows, no accuracy claim"` for topic snapshots; and `"UNMEASURED DOMAIN: method is general; accuracy measured only on the original 2 domains"` replacing `"Evaluation basis (dev gold set)"` on unmeasured/topic reports.
- **Why measured numbers are unchanged:** `D1` (`scm`) and `D2` (`nlp`) keep their exact queries, sources, and pinned snapshots (`S-cf65e55767dd7a97` and `S-b52ec2bcfe23c873`). `DomainSpec` defaults keep earlier builds identical, and unmeasured domains are refused by `build_domain_snapshot` for `scm`/`nlp` and never touch dev/test gold rows or `e5-rules-3`.
- **Tests:** `tests/unit/test_routing.py` (`test_the_registry_has_five_domains_and_two_are_measured`, `test_banners_follow_the_measured_flag`), `tests/unit/test_scope_guards.py` (`test_the_domain_banner_is_the_first_notice`, `test_an_unmeasured_domain_replaces_the_evaluation_basis`).

---

### D-190 (draft): Separate private routing prompt `e1_domain/v1`

- **Context:** `e1_formalize/v1` outputs only `scm`, `nlp`, or `other`. Changing `e1_formalize/v1` would invalidate cached E1 responses and break offline replays of prebuilt demo runs (`TH-I01`, `TH-I04`, `TH-I06`).
- **Decision:** Add a separate versioned prompt `prompts/e1_domain/v1.md` and classifier `engines/e1_idea/domain.py` (`SCHEMA_VERSION = "e1-domain-v1"`, `classify_domain`). It renders the 5 registry domains and descriptions from `domains.yaml` plus `"other"`, sends `sensitivity="private"` (Groq or local Ollama only, per D-174), and returns a `DomainLabel` (`domain`, `confidence`, `method`, `reason`). Unknown labels or `NoProviderAvailable` / `LLMValidationError` return `(other, 0.0, "none")`.
- **Why measured numbers are unchanged:** `e1_formalize/v1` is untouched; `e1_domain/v1` runs only during live typed-idea snapshot routing (`orchestration/routing.py`) and never runs on dev ideas, `eval-e1`, `eval-e4`, `eval-e5`, `eval-e6`, or offline/stored replays.
- **Tests:** `tests/unit/test_routing.py` (`test_each_confident_label_routes_to_its_domain`, `test_a_low_confidence_label_falls_back_to_similarity`, `test_a_typed_live_idea_is_routed_but_dev_ideas_and_replays_are_not`).

---

### D-191 (draft): Snapshot router `router-2` and thresholds (`LABEL_MIN = 0.6`, `SIM_MIN = 0.55`)

- **Context:** An initial router (`router-1`) relied solely on E1's `scm`/`nlp`/`other` label. With 5 domains and optional fallback when E1 providers are unavailable or uncertain, a deterministic routing order with calibrated thresholds was needed.
- **Decision:** Implement `orchestration/routing.py` (`ROUTER_VERSION = "router-2"`) for live typed runs (`--auto-snapshot` / UI `domain="auto"` or override):
  1. UI/CLI override (`--domain`, or `topic`) wins immediately (`via="override"`).
  2. Otherwise `classify_domain` (`e1_domain/v1`) routes to the named registry domain if `confidence >= LABEL_MIN` (`0.6`) (`via="e1_label"`).
  3. Otherwise compute max cosine similarity (snapshot embedder `BAAI/bge-base-en-v1.5`) between the idea text and each domain's `label + description` and seed queries (`via="embedding"`). Pick the highest-scoring domain if `score >= SIM_MIN` (`0.55`), else `"other"`.
  4. A domain keeps the requested snapshot if its domain matches, else uses its pinned snapshot, else its newest snapshot on or before `as_of`. `"other"` or a domain with no built snapshot reuses or builds a per-idea `idea-<sha256[:10]>` topic snapshot.
  - Threshold calibration: `SIM_MIN = 0.55` was chosen by eye from `scripts/calibrate_router.py` (`runs/eval_scope/router_calibration.json`) on 16 synthetic in-domain probe ideas (`inside_min = 0.5893`, `inside_max = 0.8721`, `16/16` routed to the intended domain) and 5 out-of-domain probe ideas (`outside_min = 0.3466`, `outside_max = 0.5186`), with no gold rows read.
- **Why measured numbers are unchanged:** Routing never runs for dev ideas, offline replays, stored replays, mock runs, or any `eval-*` command; it selects which corpus snapshot is searched before the workflow starts and assigns no status or condition state.
- **Tests:** `tests/unit/test_routing.py` (all 10 unit tests covering overrides, `LABEL_MIN`, `SIM_MIN`, `kept`, topic fallback, domain-without-snapshot fallback, similarity aggregation, and non-routing of dev/replay/mock runs).

---

### D-192 (draft): Idea-mode guards (`idea-guards-1`)

- **Context:** Running arbitrary typed ideas on real snapshots exposed crashes and report-quality defects observed in early breast-cancer runs (`R-01MA1A0HX9ZZC3CHBGHFBEQK3E`, `R-01MA1C2MVZAHQZYV53B2AZ1AGN`): a `paper_id()` crash on nameless citing papers, invented numbers in closure conditions, vague/generic gap sentences, ambiguous landscape paper counts, off-topic E7 feasibility quotes, and opaque `"study q11"` quote aliases.
- **Decision:** Introduce `idea-guards-1` for typed ideas on real snapshots (recording `idea_mode_guards_version: "idea-guards-1"` in `summary.json`):
  1. **Paper-ID drop (`pool_records_without_id`):** Closure pools drop provider records that lack DOI, arXiv ID, and title+year instead of raising `ValueError` in `paper_id()`.
  2. **V11 grounding on the idea path:** `form_node` passes the source paper's canonical text (`source_text`) to `form_conditions`, rejecting conditions containing numbers/qualifiers absent from both the gap quote and source paper.
  3. **Gap specificity filter (`gap-specificity/0.1`):** Rule-based filter requiring a stated limitation/gap phrase and at least 3 specific terms (or 2 plus a technical marker), logging every rejected candidate and reason.
  4. **Landscape labels:** Rename landscape coverage keys/labels to `"papers matched in this run (all roles)"` and `"papers in snapshot"` so `2030` vs `60` is unambiguous.
  5. **Feasibility relevance filter:** Enable the cross-encoder relevance filter (threshold `-9.5`) in idea mode against the idea and claims, and print `"no relevant evidence in this corpus"` when all paper-quoted facts are filtered out.
  6. **Quote alias to title:** Replace internal passage aliases (such as `"study q11"`) in E7 feasibility text with the cited paper's title.
- **Why measured numbers are unchanged:** Specificity filtering, landscape relabelling, idea-mode feasibility filtering, and quote alias replacement apply to typed idea runs (`idea_id is None`) or display labels only; `pool_records_without_id` prevents crashes on unidentifiable records that previously aborted the pool; `e5-rules-3` thresholds (`0.80` / `0.50`) and evaluation paths (`eval-e5`, `eval-e6`) are untouched.
- **Tests:** `tests/unit/test_idea_mode_guards.py` (`test_a_record_without_doi_arxiv_or_year_has_no_paper_id`, `test_the_pool_drops_records_without_a_paper_id`, `test_a_condition_with_an_invented_threshold_is_rejected`, `test_the_idea_path_passes_the_source_text_to_condition_forming`, `test_generic_sentences_are_rejected`, `test_specific_limitations_are_kept`, `test_filter_texts_logs_each_rejection`, `test_feasibility_text_names_the_paper_instead_of_the_quote_alias`), `tests/unit/test_scope_guards.py` (`test_no_relevant_paper_fact_says_so`, `test_landscape_counts_say_what_they_count`).

---

### D-193 (draft): PDF fetch policy (`FetchPolicy`) and per-domain build lock

- **Context:** Serial PDF fetching in domain snapshot builds averaged `13.5 s` per paper (200 papers ~45 min) and stalled on slow/trickling hosts (such as HAL taking >30 min) or repeated timeouts, while two concurrent builds of the same domain risked writing conflicting snapshots.
- **Decision:** Add `FetchPolicy` in `engines/e2_corpus/pdf_fetch.py` and `build_lock` in `engines/e2_corpus/domain_snapshot.py` (used by `build_domain_snapshot`, plus HTTP cache/download hardening):
  - Concurrent PDF fetching with `6` workers (`fetch_workers = 6`), interleaved across hosts, and `per_host = 2` concurrent connections (`{"arxiv.org": 1}` honoring arXiv's 1-connection / 3 s spacing).
  - Per-file time cap `file_cap_s = 45.0` seconds across all locations/attempts (plus `120 s` total deadline in HTTP download).
  - Per-host circuit breaker `breaker_after = 3` timeouts (non-timeout HTTP errors do not trip it), falling back to remaining locations or leaving papers `abstract_only`.
  - `prefer_arxiv = True` (arXiv locations ordered ahead of other OA hosts in `FetchPolicy`), plus a 40-minute fetch time budget (`fetch_minutes = 40.0`, marking incomplete-fetch snapshots `partial`).
  - Per-domain cross-process file lock `.cache/locks/build-<domain>.lock` (`build_lock` raising `BuildLocked`) and per-process/thread temporary filenames for `.cache/http` writes on Windows.
- **Why measured numbers are unchanged:** `FetchPolicy` is off by default for builds that pass `policy=None` and `fetch_workers=1`; measured `scm` (`S-cf65e55767dd7a97`) and `nlp` (`S-b52ec2bcfe23c873`) snapshots and all closure-pool evaluations are untouched.
- **Tests:** `tests/unit/test_build_speedup.py` (all 12 tests covering breaker after 3 timeouts, non-timeout exclusion, fallback, `45 s` file cap, arXiv priority & 1-connection limit, host interleaving, resume, time budget `partial`, parallel discovery ordering, and `build_lock`), `tests/unit/test_idea_mode_guards.py` (`test_a_trickling_download_is_abandoned`, `test_cache_writes_use_a_private_temp_name_and_bad_reads_are_misses`, `test_a_gzip_encoded_download_is_decoded_once`).

---

### D-194 (draft): UI export index (`runs/jobs/<job_id>.run`) and `Cache-Control: no-cache` for UI assets

- **Context:** `JobManager` stores active/completed jobs in memory, so after a server restart any open browser page clicking Export Markdown/PDF got a `404` JSON error saved as `pdf.json`/`md.json`. Separately, browsers heuristically cached ES modules under `/ui/` after local UI updates.
- **Decision:**
  1. When a UI job finishes with a `run_id`, `JobManager` writes the `run_id` to `runs/jobs/<job_id>.run`. `GET /api/runs/{job_id}/export/{fmt}` falls back to reading `runs/jobs/<job_id>.run` and serving `runs/<run_id>/report.{fmt}` through the same export-gate check (`summary.json["export"]["allowed"]`) if the job is no longer in memory.
  2. Add an HTTP middleware in `api/app.py` (`revalidate_ui`) setting `Cache-Control: no-cache` on `/` and `/ui/*` responses so browsers always revalidate ES modules via ETag (`304` when unchanged).
- **Why measured numbers are unchanged:** Both changes affect only FastAPI static asset caching and post-restart file serving under the existing E8 export gate; no engine, prompt, threshold, or verdict logic changes.
- **Tests:** `tests/integration/test_api.py` (`test_exports_still_download_after_a_server_restart`, `test_an_allowed_export_serves_markdown_and_pdf`, `test_index_and_config_routes`).

---

## Open design proposals (NOT implemented)

### Proposal A: Per-claim E6 candidates in idea mode

- **Problem observed:** In `engines/e6_align/__init__.py`, `_candidates` takes the run's top `e4_papers_per_role` (`8`) unique `COMPETITOR` papers in global `PaperRole` order (same list for every claim). On the breast-cancer idea (`R-01MA1FYHJVFXRY2KEGPXSN9GZY`), claim `CL-cbaeacbc08a309a4` (*"Use microwave radiometry"*) retrieved paper `P-815fc0b750f76c70` at rank 10 for its own search, but that paper sat at position `28` of `49` overall behind earlier claims' papers, so E6 never read it for `CL-cbaeacbc08a309a4` (see also `docs/PROPOSAL_E6_CANDIDATES.md`).
- **Proposed design (idea mode only):** When assessing a claim in idea mode (`idea_id is None`), build that claim's candidate list (`max_candidates = 8`) in priority order:
  1. `COMPETITOR` papers retrieved specifically for `claim_id` (parsed from `PaperRole.reason`: `"retrieved for claim <claim_id> at paper rank N"`), in rank order;
  2. `COMPETITOR` papers from `E1` query searches, round-robin across queries;
  3. Remaining `COMPETITOR` papers from other claims, round-robin, until `max_candidates` is filled.
  Compute per-claim coverage counts (`candidate_papers`, `full_text_papers`, `excluded_undated`, `excluded_after_as_of`) on that claim's own candidate set.
- **Constraints & governance:** Keep `eval-e6` and dev-idea behaviour untouched unless approved separately with a rerun of `eval-e6` and a `docs/DECISIONS.md` entry; no change to `e6-rules-2`, thresholds (`0.80`), or `contracts/` (`PaperRole`).

### Proposal B: Topic-relevance filter for gap candidates on topic and unmeasured snapshots

- **Problem observed:** On topic and unmeasured snapshots (for example, `R-01MA1FYHJVFXRY2KEGPXSN9GZY` on breast-cancer topic `S-187dd33c98be6621`, which produced `"sub-Saharan"` and `"Finally, we discuss"` gap sentences; and the Phase D `"outside"` Roman-architecture run `R-01MA368TQQ4Z2V2Q22TMM307TM`, whose gaps came from a Turkish aqueduct AR preservation paper), the rule-based `gap-specificity/0.1` filter checks phrasing structure, not whether a gap candidate is topically relevant to the user's idea.
- **Proposed design (idea mode on unmeasured/topic snapshots only):**
  1. Score each verified `GAP_SOURCE` candidate sentence (or gap statement) against the idea text using the already-loaded local cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
  2. Filter out candidates scoring below a fixed topic-relevance threshold before `form_gaps()` / condition generation, logging every dropped candidate and its score in `summary.json` under Limits.
  3. Calibrate the threshold solely on synthetic out-of-domain and in-domain probe ideas (never on `data/gold/dev/` or `data/gold/test/`).
  4. Keep the filter off for measured domains (`scm`, `nlp`) and all evaluation commands (`eval-e4`, `eval-e5`, `eval-e6`), and record it as a `docs/DECISIONS.md` entry before enabling.
