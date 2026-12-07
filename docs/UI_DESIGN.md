# UI design (Phase 5U)

Status: step 2 (D-185). The UI is plain HTML, CSS and ES modules in `api/static/ui/`, served by
`gaptrace serve` at `/` with hash routes. The Phase 5 form stays at `/basic`. The step 1
prototype stays in `api/static/proto/` for reference. Screenshots: `docs/ui_screens_step2/`
(made with `node scripts/ui_shots.mjs`).

## Visual direction

The look is an evidence ledger: a calm reading surface with sharp instrument-like accents.

**Palette.**
- Light theme only, whatever the OS setting: warm paper (`#f7f5f0`) with ink text
  (`#1c1b19`). There is no dark theme.
- There is one accent, indigo (`#4f46e5`). It is used for interaction (links, focus, the
  selected state) and for the Start and Live animations.
- Status colours always come with an icon and the label word, so no meaning rests on colour
  alone:

  | Status | Colour | Icon |
  | --- | --- | --- |
  | OPEN | amber | hollow ring ○ |
  | PARTIALLY_ADDRESSED | cyan | half disc ◐ |
  | CLOSED | green | full disc ● |
  | UNDETERMINED | slate | dashed ring with "?" |
  | `invalid_at_source` | slate | struck ring |
  | NOT_YET_VERIFIED (UI label only, a gap with no verdict in the run) | plain grey | warning triangle |

**Type.** Only fonts installed with Windows are used, so nothing is fetched or vendored.
- Segoe UI Variable for headings and body.
- Bahnschrift for small capitals, labels and tabular dates.
- Cambria for verified quotes, which read as quoted text.
- Consolas for IDs and offsets.
- The scale is 1.25: 12, 14, 16, 20, 25, 31, 39 px.

**Spacing.** A 4 px base: 4, 8, 12, 16, 24, 32, 48, 64.

**Motion.** Motion is only for state:
- 160 ms ease-out for hover and selection;
- 280 ms for the drawer;
- the timeline lanes draw in 600 ms with a 60 ms stagger on load.

With `prefers-reduced-motion`, everything appears in its final state with no movement.

## Routes and screens

| Route | Screen |
| --- | --- |
| `#/` | **Start.** A canvas particle field (at most 1500 dots) drifts, then forms "GapTrace"; the cursor repels the dots and they spring back. On submit the dots form the idea's first words (or "Replay TH-I06"). The loop pauses when the tab is hidden and sleeps once the dots settle; with reduced motion the word is drawn once. One idea box, Options (as-of date, snapshot, live or mock for typed ideas), three demo replay chips, and one line on what the tool shows and does not claim. On screens 1100 px or wider, a hanging paper mobile sits in the side margins only (5 to 7 faceted diamonds and triangles in two tones, plus two index cards, each with a one-line verified quote and a check mark): a slow pendulum sway with different periods and a few pixels of parallax toward the cursor, placed per vertical band so no piece touches the title, idea box or chips; static under reduced motion, hidden below 1100 px, and only on Start. The header logo is hidden on Start (the dotted title stands in for it). |
| `#/stored/RUN` | **Replay of a stored run** (D-187). Plays a finished run folder's logged stage order at a watchable pace with no engine call, then opens its Results, Report and Full evidence (job ID `stored:RUN`). The Start screen offers the newest stored real run of each demo idea; the "Re-run" chips run the engine again offline from the cache. |
| `#/run/JOB` | **Live run.** Uses the full height. Left: a larger E1 to E8 strip in run order (E5 groups forming, closure retrieval, the closure step and verification, with a pip per step) with a dot flow up to the running stage (stage counts appear under each step from the finished report, and the dot stream thins by their ratio); under it "Open the results" (disabled until the run finishes, in a fixed place) with the export-check chip beside it; then the live feed. Right: a "Now" card with the current step, one plain line and four counters (papers found, papers read, quotes verified, gaps checked), each taken from the run's own report and shown only once the step that produced it is done (a dash until then; never an estimate). The feed is a keyed list: only new log lines are appended, each fades in once, existing rows are never touched and nothing re-renders when the log is unchanged. It has a fixed height showing the latest 6 rows with soft fades at the top and bottom, a hidden scrollbar, and is focusable so older rows scroll by wheel or keyboard. Steps with no logged event show as done in the strip with no feed row. Polling the job makes a reload reconnect; a job the server forgot (restart) says so. Checked by `scripts/ui_live_shots.mjs` (feed MutationObserver, overflow, keyboard, reduced motion, network audit). |
| `#/results/JOB` | **Results**, reduced density: Replay chip with an "i" popover (idea ID, as-of, snapshot, run, profile); the idea clamped to 2 lines with "Show full"; Anticipation as one headline sentence, claim chips with their labels and one short verified quote; the gap timeline as single-line rows (statement, line, badge; source paper and dates on hover or focus; a diamond for the closing paper); Feasibility as five chips (facts and hypotheses); Undetermined as a count with "Why?"; one export-status chip. A magnifier on each section and each gap row opens the evidence drawer. |
| `#/report/JOB` | **Report.** The export status with the exact export message, the quote and wording checks, Markdown and PDF downloads only when export is allowed, and the report preview. |
| `#/evidence/JOB/TAB` | **Full evidence**, tabs Anticipation, Gaps, Limits, Method: every claim and gap with all its evidence, the limits as reported, and the method, evaluation basis, rule versions and landscape. |

The drawer holds what left the cards: why a label, gap alignment and outcome, the papers
searched, closest work (labelled as similarity), the closing paper and the stored status
before it, the source quote highlighted in its passage with its section, closure conditions
as collapsed rows (state badge; expand for adequacy, strength, reasons and quotes), "How we
searched" (collapsed) and the UNDETERMINED reason codes. Nothing was removed, only moved.

**Background and motion.** Result pages have a quiet dot grid with a cursor spotlight (a CSS
mask, no canvas) and a slight scroll parallax; cards are opaque, so dots never sit behind
text. Timeline lines draw when the card scrolls into view; hovering a row dims the others;
the closing-paper diamond pulses once. In the drawer the quote's highlight sweeps in.

## Data the API does not return (proposals)

P-UI-1 and P-UI-2 were approved on 2026-12-07 as additive, read-only report fields and are
implemented (D-185, see below). P-UI-6, the stored-run player, is implemented (D-187; it was
asked for as "P-UI-4"). P-UI-3, P-UI-4, P-UI-5 and P-UI-7 remain proposals.

| ID | Needed for | Missing today | Proposal |
| --- | --- | --- | --- |
| P-UI-1 | Timeline: the closing paper's date | Supporting quotes carry paper ID and title, but no available date | Add `available_date` to each evidence item in the report sections, or a `papers` map (ID, title, date, arXiv ID or DOI) on the report response |
| P-UI-2 | Timeline: status before and after the closing paper | A run computes one verdict, at the as-of date | Either show only the as-of verdict (no change), or let a run store a second verdict at the day before the closing paper's date (an engine change, so out of scope for 5U) |
| P-UI-3 | Drawer: the quote highlighted in its passage, and the section | Quotes come without the chunk text or a section name | A read-only route `GET /api/runs/{job_id}/passages/{chunk_id}` returning the chunk text and section, for chunks the report cites |
| P-UI-4 | A link to the paper | Only the paper ID and title | Part of the P-UI-1 `papers` map (arXiv ID or DOI, giving the URL) |
| P-UI-5 | Live feed of papers found and passages read | The job log holds step names and pool progress only | Add paper titles and passage counts as log lines, still with no idea text and no keys |
| P-UI-6 | Replay and showing a stored run | Implemented (D-187) as the stored-run player | `GET /api/stored-runs`, `/{run_id}`, `/{run_id}/report`, `/{run_id}/export/{fmt}`; route `#/stored/RUN` |
| P-UI-7 | "Recommendations" | Not produced by any engine | Leave it out; show feasibility only |

### Additive report fields (D-185)

`GET /api/runs/{job_id}/report` keeps every existing field and gains three, computed by
`api/enrich.py` from stored records (read-only; mock records excluded):

```json
"gap_timeline": {"G-...": {"closing_paper": {"paper_id": "P-...", "title": "...", "available_date": "2023-11-08"} | null,
                           "basis_conditions": ["K-..."],
                           "status_before": {"status": "OPEN", "as_of": "2023-05-01", "rule_version": "e5-rules-3"} | null,
                           "note": "No verdict under e5-rules-3 was stored for a date before 2023-11-08." | null}},
"passages": {"E-...": {"chunk_id": "C-...", "section": "2.3 RELATED WORK", "text": "...",
                       "quote_start": 724, "quote_end": 885, "quote_in_passage": true} | null},
"enrichment": {"version": "ui-enrich/1", "note": null}
```

Closing paper (display only): for each MET or PARTLY_MET condition, the earliest available
supporting paper; the closing paper is the latest of those. Only CLOSED and
PARTIALLY_ADDRESSED gaps have one. `status_before` is the latest stored verdict of the same
rule version dated before the closing paper; there is none for the demo gaps today (their
verdicts are all at the as-of date), so the drawer prints the note.
