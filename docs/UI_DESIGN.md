# UI design (Phase 5U)

Status: step 1 checkpoint. Only the results screen exists, as a static prototype in
`api/static/proto/`, fed by the stored TH-I06 offline replay (R-01M981CK4X1EX7JZ0P04316ENC). The
other screens wait for approval.

## Visual direction

The look is an evidence ledger: a calm reading surface with sharp instrument-like accents.

**Palette.**
- Light mode is warm paper (`#f7f5f0`) with ink text (`#1c1b19`). Dark mode is graphite
  (`#141517`) with soft paper text. Both follow the OS setting.
- There is one accent, indigo (`#4f46e5`, `#8b87ff` in dark mode). It is used only for
  interaction: links, focus and the selected state.
- Status colours always come with an icon and the label word, so no meaning rests on colour
  alone:

  | Status | Colour | Icon |
  | --- | --- | --- |
  | OPEN | amber | hollow ring ○ |
  | PARTIALLY_ADDRESSED | cyan | half disc ◐ |
  | CLOSED | green | full disc ● |
  | UNDETERMINED | slate | dashed ring with "?" |
  | `invalid_at_source` | slate | struck ring |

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

## Screens (4)

1. **Start.** The idea box, three example-idea chips (the demo ideas) and one line on what the
   tool does and does not claim.
2. **Live run.** The E1 to E8 pipeline strip, a plain-words status line, and a gently
   scrolling feed. Reload reconnects to the running job.
3. **Results.** Built as the prototype:
   - the idea and its claims;
   - the anticipation card;
   - the gap timeline;
   - the evidence drawer;
   - feasibility, marked advisory;
   - limits and UNDETERMINED reasons.
4. **Report.** The templated report preview, the Markdown and PDF export buttons, and the
   refusal message with its exact reasons.

## Interactions

- **Anticipation card:**
  - claim tabs (arrow keys move between them) switch the label, the verified quote and the
    paper;
  - the "closest work" list is labelled as similarity only.
- **Gap timeline:**
  - each lane is a button, operable with the keyboard;
  - hover shows the dates;
  - click or Enter opens the evidence drawer;
  - status filters toggle lanes.
- **Evidence drawer:**
  - it slides in from the right; Esc or the close button closes it, and focus returns to the
    lane;
  - it shows the gap's verified source quote with offsets, the paper and its date, and each
    closure condition with its state, its reasons in plain words and its supporting quotes.
- **UNDETERMINED:** shown as a result with its reason in plain words (for example "Only 2
  passages found; 8 are needed"), never as an error.
- **Unverified, mock or stub content:** carries a visible "unverified" or "mock" mark, and the
  export buttons show the refusal reasons instead of downloading.
- **Replay (demo mode):** plays a stored run through screens 2 and 3 at a watchable pace,
  labelled "Replay of a stored run" throughout.

## Data the API does not return (proposals, not added)

The hard rule is to propose, not add. The prototype therefore leaves these parts out.

| ID | Needed for | Missing today | Proposal |
| --- | --- | --- | --- |
| P-UI-1 | Timeline: the closing paper's date | Supporting quotes carry paper ID and title, but no available date | Add `available_date` to each evidence item in the report sections, or a `papers` map (ID, title, date, arXiv ID or DOI) on the report response |
| P-UI-2 | Timeline: status before and after the closing paper | A run computes one verdict, at the as-of date | Either show only the as-of verdict (no change), or let a run store a second verdict at the day before the closing paper's date (an engine change, so out of scope for 5U) |
| P-UI-3 | Drawer: the quote highlighted in its passage, and the section | Quotes come without the chunk text or a section name | A read-only route `GET /api/runs/{job_id}/passages/{chunk_id}` returning the chunk text and section, for chunks the report cites |
| P-UI-4 | A link to the paper | Only the paper ID and title | Part of the P-UI-1 `papers` map (arXiv ID or DOI, giving the URL) |
| P-UI-5 | Live feed of papers found and passages read | The job log holds step names and pool progress only | Add paper titles and passage counts as log lines, still with no idea text and no keys |
| P-UI-6 | Replay and showing a stored run | Jobs live in memory; a stored run cannot be opened | A read-only route `GET /api/stored-runs/{run_id}/report` with the same shape as the job report |
| P-UI-7 | "Recommendations" | Not produced by any engine | Leave it out; show feasibility only |

Until these are approved, the prototype timeline runs from each gap source's date (`t0`) to
the as-of verdict. It shows no closing-paper marker.
