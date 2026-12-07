// Evidence views shared by the drawer and the Full evidence page. Everything the earlier
// Results screen showed lives here now: it is moved behind the evidence icon, not removed.
import { fmtDay, fmtNum, plural, quoteInPassage } from "./ui.js";
import { ALIGNMENT, ANTICIPATION, CONDITION_STATE, FEASIBILITY_RATING, GAP_STATUS, OUTCOME,
  badge, esc, gapStatus, icon, plainReason, shownLabel } from "./vocab.js";

export function context(report, job) {
  const gaps = new Map(), unverified = new Set();
  for (const c of report.citation_checks || []) if (!c.quote_verified) unverified.add(c.evidence_id);
  for (const s of report.sections) if (s.title === "Gap verdicts") s.items.forEach((g) => gaps.set(g.gap_id, g));
  return { report, job, gaps, unverified, timeline: report.gap_timeline || {} };
}

const reasons = (codes) => codes?.length
  ? `<ul class="reasons">${codes.map((r) => `<li>${esc(plainReason(r))} <span class="mono">${esc(r)}</span></li>`).join("")}</ul>` : "";

export function coverage(g) {
  let c;
  try { c = JSON.parse(g.coverage_notes || "null")?.coverage; } catch { c = null; }
  if (!c) return `Coverage was not recorded for this gap. Search rounds: ${g.search_rounds ?? 0}.`;
  const per = Object.values(c.passages_per_condition || {});
  const parts = [];
  if (c.papers_at_as_of != null) parts.push(`${fmtNum(c.papers_at_as_of)} papers available by the as-of date`);
  if (c.full_text_papers != null) parts.push(`${fmtNum(c.full_text_papers)} with full text`);
  if (c.sources_used != null) parts.push(`${c.sources_used} discovery sources`);
  if (per.length) parts.push(`${Math.min(...per)}–${Math.max(...per)} passages read per condition`);
  const skips = (c.affecting_skips || []).length;
  return `Searched ${parts.join(", ")}.${skips ? ` ${plural(skips, "skipped source")} affected coverage.` : ""} Search rounds: ${g.search_rounds ?? 0}.`;
}

export function undeterminedCodes(g) {
  return [...new Set((g.conditions || []).filter((c) => c.state === "UNDETERMINED")
    .flatMap((c) => c.reason_codes || []).filter((r) => r !== "strength_not_applicable"))];
}

/* ---------- a claim ---------- */

export function leadEvidence(a) {
  const lead = a.anticipating_papers?.[0];
  return (lead && a.evidence?.find((e) => e.paper_id === lead.paper_id)) || a.evidence?.[0] || null;
}

export function claimDetail(ctx, a, { heading = "h2" } = {}) {
  const ev = leadEvidence(a);
  const gapLinks = (a.aligned_gap_ids || []).filter((g) => ctx.gaps.has(g))
    .map((g) => `<button class="linkish" data-open-gap="${esc(g)}">${esc(ctx.gaps.get(g).statement)}</button>`);
  const others = (a.evidence || []).filter((e) => e !== ev);
  return `
    <header class="dt-head">
      <p class="eyebrow">Claim · <span class="mono">${esc(a.claim_id)}</span></p>
      <div class="cp-top">${badge(shownLabel(a), ANTICIPATION, "lg")}</div>
      <${heading} class="dt-title" ${heading === "h2" ? 'id="drawer-h"' : ""}>${esc(a.claim)}</${heading}>
    </header>
    <section class="dr-sec"><h3>Closest verified quote</h3>
      ${ev ? quoteInPassage(ctx, ev) : `<p class="subtle">No qualifying quote was found in the papers searched.</p>`}
      ${others.length ? `<details class="more"><summary>${plural(others.length, "more quote")}</summary>
        <div class="stack">${others.map((e) => quoteInPassage(ctx, e)).join("")}</div></details>` : ""}</section>
    ${a.reason_codes?.length ? `<section class="dr-sec"><h3>Why this label</h3>${reasons(a.reason_codes)}</section>` : ""}
    <section class="dr-sec"><h3>Gap alignment and outcome</h3>
      <dl class="facts">
        <dt>Gap alignment</dt><dd>${badgeText(a.gap_alignment, ALIGNMENT)}${gapLinks.length ? `<span class="gaplinks">${gapLinks.join("")}</span>` : ""}</dd>
        <dt>Outcome</dt><dd>${badgeText(a.gap_outcome, OUTCOME)}</dd>
        ${a.alignment_reasons?.length ? `<dt>Alignment reasons</dt><dd>${reasons(a.alignment_reasons)}</dd>` : ""}
        <dt>Rules</dt><dd class="mono">${esc(a.rules_version || "")}</dd>
      </dl></section>
    <section class="dr-sec"><h3>Papers searched</h3><p class="body-s">${esc((a.search_scope || "").replace(/^UNDETERMINED:\s*/, ""))}</p></section>
    ${a.closest_work?.length ? `<section class="dr-sec"><h3>Closest work</h3>
      <ul class="closest">${a.closest_work.map((p) => `<li>${esc(p.title)}</li>`).join("")}</ul>
      ${a.closest_work_note ? `<p class="subtle">${esc(a.closest_work_note)}</p>` : ""}</section>` : ""}`;
}

const badgeText = (code, table) => `<span class="code-w">${esc(table[code] || code || "")}</span> <span class="mono">${esc(code || "")}</span>`;

/* ---------- a gap ---------- */

export function timelineFacts(ctx, g) {
  const t = ctx.timeline[g.gap_id];
  if (!t) return `<p class="subtle">The closing date was not computed for this report.</p>`;
  if (!t.closing_paper) return `<p class="body-s">${esc(t.note || "")}</p>`;
  const before = t.status_before
    ? `${badge(t.status_before.status, GAP_STATUS)} <span class="body-s">stored verdict as of ${esc(fmtDay(t.status_before.as_of))} (<span class="mono">${esc(t.status_before.rule_version)}</span>)</span>`
    : `<span class="body-s">${esc(t.note || "No earlier stored verdict.")}</span>`;
  return `<dl class="facts">
      <dt>Paper</dt><dd><b>${esc(t.closing_paper.title || t.closing_paper.paper_id)}</b>, available ${esc(fmtDay(t.closing_paper.available_date))}</dd>
      <dt>Status before it</dt><dd>${before}</dd>
      <dt>Based on</dt><dd>${(t.basis_conditions || []).map((c) => `<span class="mono">${esc(c)}</span>`).join(", ")}: the latest of each met condition's earliest supporting paper</dd>
    </dl>`;
}

export function conditionRow(ctx, c, { open = false } = {}) {
  return `<details class="cond" ${open ? "open" : ""}>
      <summary><span class="cond-t">${esc(c.text)}</span>${badge(c.state, CONDITION_STATE)}${icon("chev", "ico chev")}</summary>
      <div class="cond-body">
        <div class="cond-meta"><span class="badge b-plain">Adequacy ${esc(c.adequacy)}</span><span class="badge b-plain">Strength ${esc(c.evidence_strength)}</span>
          <span class="mono">${esc(c.condition_id)}</span></div>
        ${reasons(c.reason_codes)}
        ${c.summary ? `<p class="body-s">${esc(c.summary)}</p>` : ""}
        ${(c.support || []).map((e) => quoteInPassage(ctx, e)).join("")}
        ${c.counter_ids?.length ? `<p class="subtle">${plural(c.counter_ids.length, "contradicting item")} kept with this condition: ${c.counter_ids.map((x) => `<span class="mono">${esc(x)}</span>`).join(", ")}</p>` : ""}
      </div>
    </details>`;
}

export function gapDetail(ctx, g, { heading = "h2", open = false } = {}) {
  const codes = g.status === "UNDETERMINED" ? undeterminedCodes(g) : [];
  return `
    <header class="dt-head">
      <p class="eyebrow">Gap · <span class="mono">${esc(g.gap_id)}</span></p>
      <div class="cp-top">${badge(gapStatus(g), GAP_STATUS, "lg")}${g.invalid_at_source ? `<span class="badge b-plain">${icon("struck")}invalid_at_source</span>` : ""}</div>
      <${heading} class="dt-title" ${heading === "h2" ? 'id="drawer-h"' : ""}>${esc(g.statement)}</${heading}>
      <p class="subtle">${esc(g.source_paper?.title || "")} · stated ${esc(fmtDay(g.t0))}${g.status ? ` · verdict as of ${esc(fmtDay(g.as_of))} · rules <span class="mono">${esc(g.rule_version)}</span>` : ""}</p>
    </header>
    ${!g.status ? `<section class="dr-sec"><h3>No verdict in this run</h3><p class="body-s">${esc(g.summary || "")}</p>
      <p class="subtle">NOT_YET_VERIFIED is a display label, not a verdict.</p></section>` : ""}
    ${codes.length ? `<section class="dr-sec"><h3>Why UNDETERMINED</h3>${reasons(codes)}</section>` : ""}
    <section class="dr-sec"><h3>Closing paper</h3>${timelineFacts(ctx, g)}</section>
    <section class="dr-sec"><h3>The gap, as its source states it</h3>
      ${(g.source_quotes || []).map((e) => quoteInPassage(ctx, e)).join("") || `<p class="subtle">No source quote.</p>`}</section>
    <section class="dr-sec"><h3>Closure conditions, frozen before the search</h3>
      <div class="conds">${(g.conditions || []).map((c) => conditionRow(ctx, c, { open })).join("") || `<p class="subtle">No conditions were formed.</p>`}</div></section>
    <details class="dr-sec how" ${open ? "open" : ""}><summary><h3>How we searched</h3>${icon("chev", "ico chev")}</summary>
      <p class="body-s">${esc(coverage(g))}</p></details>
    ${g.summary && g.status ? `<section class="dr-sec"><h3>Summary</h3><p class="body-s">${esc(g.summary)}</p></section>` : ""}`;
}

/* ---------- undetermined, feasibility, timeline help ---------- */

export function undeterminedDetail(ctx) {
  const gaps = [...ctx.gaps.values()].filter((g) => g.status === "UNDETERMINED");
  const unverified = [...ctx.gaps.values()].filter((g) => !g.status);
  const claims = (ctx.report.sections.find((s) => s.title === "Alignment")?.items || []).filter((a) => shownLabel(a) === "UNDETERMINED");
  return `
    <header class="dt-head"><p class="eyebrow">Limits</p><h2 class="dt-title" id="drawer-h">Why some results are UNDETERMINED</h2>
      <p class="subtle">The evidence or the search was not enough to decide. These are results, not errors.</p></header>
    ${gaps.map((g) => `<section class="dr-sec">
        <button class="linkish block" data-open-gap="${esc(g.gap_id)}">${esc(g.statement)}</button>
        <p class="subtle">${esc(g.source_paper?.title || "")}</p>
        ${reasons(undeterminedCodes(g)) || `<p class="body-s">The evidence or coverage was not enough for a decision.</p>`}</section>`).join("")}
    ${claims.map((a) => `<section class="dr-sec"><p class="body-s"><b>${esc(a.claim)}</b></p>
        <p class="body-s">${esc((a.search_scope || "").replace(/^UNDETERMINED:\s*/, ""))}</p>${reasons(a.reason_codes)}</section>`).join("")}
    ${unverified.map((g) => `<section class="dr-sec">${badge("NOT_YET_VERIFIED", GAP_STATUS)}
        <button class="linkish block" data-open-gap="${esc(g.gap_id)}">${esc(g.statement)}</button>
        <p class="body-s">${esc(g.summary || "")}</p></section>`).join("")}
    ${!gaps.length && !claims.length && !unverified.length ? `<p class="body-s">Nothing was left undetermined.</p>` : ""}`;
}

export function feasibilityDetail(ctx, focus) {
  const dims = ctx.report.sections.find((s) => s.title === "Feasibility")?.items || [];
  const ratingCls = { SUPPORTED_BY_FACTS: "b-closed", HYPOTHESIS_ONLY: "b-plain", NOT_ASSESSED: "b-undet" };
  return `
    <header class="dt-head"><p class="eyebrow">Feasibility · advisory</p><h2 class="dt-title" id="drawer-h">What is measured and what is assumed</h2>
      <p class="subtle">Facts are measured on this laptop or quoted from a paper. Hypotheses are labelled and are not findings. No feasibility score is computed.</p></header>
    ${dims.map((d) => `<details class="dim" ${d.dimension === focus || !focus ? "open" : ""} id="dim-${esc(d.dimension)}">
      <summary><span class="dim-name">${esc(d.dimension)}</span>
        <span class="badge ${ratingCls[d.rating] || "b-plain"}">${esc(FEASIBILITY_RATING[d.rating] || d.rating)}</span>${icon("chev", "ico chev")}</summary>
      <p class="body-s dim-why">${esc(d.rationale || "")}</p>
      <ul class="items">${(d.items || []).map((x) => `<li class="item"><span class="lab ${esc(x.label)}">${esc(x.label)}</span>
        <span>${esc(x.text)}${x.measurement ? `<span class="src-line">Measured: ${esc(x.measurement.value)} ${esc(x.measurement.unit)} · ${esc(x.measurement.how)}</span>` : ""}
          ${x.source_quote ? `<span class="src-line">Quoted: “${esc(x.source_quote.quote || "")}”</span>` : ""}
          ${x.reason ? `<span class="src-line">${esc(x.reason)}</span>` : ""}</span></li>`).join("")}</ul>
    </details>`).join("") || `<p class="body-s">Feasibility was not assessed in this run.</p>`}`;
}

export function timelineHelp(ctx) {
  const gaps = [...ctx.gaps.values()];
  return `
    <header class="dt-head"><p class="eyebrow">Gap timeline</p><h2 class="dt-title" id="drawer-h">How to read the timeline</h2></header>
    <section class="dr-sec"><ul class="reasons">
      <li>Each row is one gap, from the date its source paper stated it to its verdict at the as-of date.</li>
      <li>The line style follows the verdict: solid for OPEN, half-filled for PARTIALLY_ADDRESSED, solid green for CLOSED, dashed for UNDETERMINED. A gap with no verdict in this run has no line and the display label NOT_YET_VERIFIED.</li>
      <li>A diamond marks the closing paper: the date from which every met condition had stored support.</li>
      <li>Hover or focus a row for its source paper and dates; select it for the full evidence.</li></ul></section>
    <details class="dr-sec how"><summary><h3>How we searched</h3>${icon("chev", "ico chev")}</summary>
      <ul class="reasons">${gaps.map((g) => `<li><b>${esc(g.statement.slice(0, 80))}${g.statement.length > 80 ? "…" : ""}</b><br>${esc(coverage(g))}</li>`).join("")}</ul></details>`;
}
