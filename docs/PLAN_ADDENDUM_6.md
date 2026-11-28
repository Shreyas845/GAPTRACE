PLAN ADDENDUM 6 (2026-11-28). Phase 5: E6 idea alignment, E7 feasibility, E8 report, API and UI. Wins over PLAN.md and Addenda 1-5 on conflict. Rules C1-C10, D1-D7 and V1-V12 still apply. Recorded as given by Shreyas; decisions taken under it start at D-161.

PHASE 5: E6 idea alignment, E7 feasibility, E8 report, API and UI. Start by confirming tag phase-4b and a clean tree. Record this as Addendum 6 and number new decisions. Do not touch gold files or tune thresholds on dev rows. Stub removal is the main goal: after this phase no E6-E8 stub may remain in any export.

PART 0: E5 fixes (small, do first, then tag phase-4c)
0.1 Extraction miss: for HA-G09 "after", print the raw Groq extractor output for the top 6 passages of arXiv:2010.01550 (prompt tokens, response, validation errors, dropped quotes). Say why no finding came back. Fix the cause if it is a bug or truncation. Rerun that run.
0.2 NLI premise: use the verified extracted quote (plus its enclosing sentence if needed), not the whole chunk. Keep the 0.5 gate and all thresholds. Tests.
0.3 Caption rule: quotes from table or figure captions cannot give DEMONSTRATED (cap CLAIMED). Test with the SY-G09 DEITSP caption.
0.4 Second-opinion disagreement: if the second opinion says none, the condition cannot be MET. Bump the rules version. Test. Report how SY-G09 changes.
0.5 Graph gap pools: the workflow builds or reuses the same cached gap pool as verify-gap for each gap, within budgets and the depth profile. Add a command to prebuild and cache pools for an idea. Rerun TH-I06 and report coverage and real call counts.
0.6 Groq keys: report how many Groq keys were loaded (count only, never values) and which key each failed call used. Make private-call routing rotate across keys. Optional local Ollama provider for private roles only, behind a flag, off by default; tests that idea text never reaches Google or OpenRouter. Do not install anything without my yes.
0.7 Rerun eval-e5 with reused pools; report the same tables as before with before/after for each change. Tag phase-4c.

PART A: read before building
A1 Read the plan, addenda and engine matrix in the repo for E6, E7 and E8, and CLAUDE.md. Follow them. Where the plan is silent, propose a default, record it as a numbered decision, and continue.
A2 Print a short design note: inputs and outputs of E6, E7, E8, the data contracts between them and E5, and every place an LLM is used.

PART B: build (tests first for each rule)
B1 E6 idea alignment: take the formalized idea (E1), retrieve prior art from the snapshot and pools, and judge the idea against each verified gap and against anticipating papers. The LLM extracts features only. A deterministic rule assigns the alignment label (for example NOVEL, PARTIALLY_ANTICIPATED, ANTICIPATED, UNDETERMINED). Every label cites verified quotes. No evidence means UNDETERMINED, never NOVEL. Respect available_date and the leakage rule.
B2 E7 feasibility: a capped loop that produces separate dimensions (data, compute on an RTX A2000 8 GB / 32 GB RAM laptop, methods, time, risk) with FACT, CONCLUSION or HYPOTHESIS labels. Facts need a source or a measured number. No composite score. Hypotheses must be labelled and never presented as findings.
B3 E8 report: templated, no free generation of conclusions. Sections: idea summary, landscape (E3), gap verdicts with verified quotes (E5), alignment (E6), feasibility (E7), limits and unverified items. Every claim traces to a stored verdict or quote. Show HUMAN_VERIFIED counts and confidence. Export as Markdown and PDF. Refuse the export if any record is a stub or unverified quote.
B4 API and UI: FastAPI endpoints to submit an idea, poll status, and fetch the report; a simple local web UI (laptop only, no cloud) that shows progress, each gap verdict with its quotes and sources, the alignment and feasibility sections, and the export button. Long steps run as background jobs with clear status, timeouts and a heartbeat log. Cached pools must make a repeat run fast.
B5 Demo support: a command that prebuilds and caches everything for a given idea (pools, extraction, verdicts), and an offline mode that replays cached results without network. Document the exact steps to run a demo.
B6 Privacy: idea text only to Groq and local providers. Tests for every route. Never log keys.

PART C: verify
C1 Run TH-I06 end to end with real LLMs and report bounds, real call counts, and every verdict. Then run two more ideas from the dev ideas file (not the sealed set; the sealed set is never opened).
C2 Eval E6 on Thanuj's dev ideas that have anticipating_paper_id or target_row_id (report counts as n/N with HUMAN_VERIFIED counts; do not claim significance).
C3 Full checks: tests, ruff, mypy, migrations. Update CLAUDE.md and the README implemented/planned markers. Commit and tag phase-5.

DONE WHEN: no stubs in exports; TH-I06 produces a complete report; the UI runs on the laptop with the cached demo flow; all tests pass; Addendum 6 and decisions recorded.
