// Results screen (prototype). Reads a report in the exact shape of GET /api/runs/{id}/report.
// Nothing here assigns a label: every status and state is shown as the rules returned it.
import { ALIGNMENT, ANTICIPATION, CONDITION_STATE, FEASIBILITY_RATING, GAP_STATUS, OUTCOME,
  badge, esc, icon, plainReason } from "./vocab.js";

const params = new URLSearchParams(location.search);
const REPORT_URL = params.get("report") || "fixtures/th-i06-report.json";
const JOB_URL = params.get("job") || "fixtures/th-i06-job.json";

const $ = (sel, root = document) => root.querySelector(sel);
const fmtMonth = (iso) => new Date(iso + "T00:00:00Z").toLocaleDateString("en-GB", { month: "short", year: "numeric", timeZone: "UTC" });
const fmtDay = (iso) => new Date(iso + "T00:00:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });

let state = { report: null, job: null, gaps: new Map(), unverified: new Set(), lastTrigger: null };

async function load() {
  try {
    const [report, job] = await Promise.all([getJson(REPORT_URL), getJson(JOB_URL)]);
    state.report = report;
    state.job = job;
    render();
  } catch (err) {
    const box = $("#failure");
    box.hidden = false;
    box.innerHTML = `<strong>The results could not be loaded.</strong><br><span class="subtle">${esc(err.message)}</span>`;
  } finally {
    $("#main").setAttribute("aria-busy", "false");
  }
}

async function getJson(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}

const section = (title) => state.report.sections.find((s) => s.title === title)?.items || [];

function render() {
  const { report } = state;
  for (const c of report.citation_checks || []) if (!c.quote_verified) state.unverified.add(c.evidence_id);
  for (const g of section("Gap verdicts")) state.gaps.set(g.gap_id, g);
  renderMeta();
  renderIdea();
  renderAnticipation();
  renderTimeline();
  renderFeasibility();
  renderLimits();
  renderFoot();
  const deep = params.get("gap");   // deep link to one gap's evidence
  if (deep && state.gaps.has(deep)) openDrawer(deep, document.querySelector(`.lane[data-gap="${CSS.escape(deep)}"]`));
}

function renderMeta() {
  const j = state.job;
  const replay = j.mode === "offline" ? `<span class="chip replay"><span class="dot"></span>Offline replay of a stored run</span>`
    : j.mode === "mock" ? `<span class="chip replay" style="color:var(--anticipated)">Mock data, never exported</span>` : "";
  $("#runmeta").innerHTML = `${replay}
    <span class="chip">Idea <b>${esc(j.idea_id || "typed")}</b></span>
    <span class="chip">As of <b>${esc(fmtDay(j.as_of))}</b></span>
    <span class="chip">Snapshot <b class="mono" style="font-size:inherit;color:inherit">${esc(j.snapshot)}</b></span>`;
}

function renderIdea() {
  const idea = section("Idea")[0];
  $("#idea").innerHTML = `<p class="eyebrow" id="idea-h">Idea${state.job.idea_id ? " · " + esc(state.job.idea_id) : ""}</p>
    <p class="idea-text">${esc(idea.text)}</p>
    <div class="idea-meta">
      <span><b>${idea.claims.length}</b> claims extracted</span>
      <span>Domain <b>${esc(idea.domain_labels?.[0]?.label || "unknown")}</b></span>
      ${idea.target_problems?.length ? `<span>Targets: ${idea.target_problems.map((p) => `<b>${esc(p)}</b>`).join("; ")}</span>` : ""}
    </div>`;
}

/* ---------- anticipation ---------- */

function shownLabel(a) {
  // D-163: an UNDETERMINED claim is stored as NONE_FOUND_IN_SCOPE with a scope starting "UNDETERMINED:".
  return a.anticipation === "NONE_FOUND_IN_SCOPE" && (a.search_scope || "").startsWith("UNDETERMINED:")
    ? "UNDETERMINED" : a.anticipation;
}

function renderAnticipation() {
  const items = section("Alignment");
  const host = $("#anticipation");
  host.querySelector(".sk")?.remove();
  const body = document.createElement("div");
  body.className = "ant-body";
  body.innerHTML = `<div class="claims" role="tablist" aria-label="Claims" aria-orientation="vertical">
      ${items.map((a, i) => `<button class="claim-tab" role="tab" id="tab-${i}" aria-controls="claim-panel"
          aria-selected="${i === 0}" tabindex="${i === 0 ? 0 : -1}" data-i="${i}">
          ${badge(shownLabel(a), ANTICIPATION)}
          <span class="ct-text">${esc(a.claim)}</span></button>`).join("")}
    </div>
    <div class="claim-panel" id="claim-panel" role="tabpanel"></div>`;
  host.append(body);
  const tabs = [...body.querySelectorAll(".claim-tab")];
  const select = (i, focus) => {
    tabs.forEach((t, k) => { t.setAttribute("aria-selected", k === i); t.tabIndex = k === i ? 0 : -1; });
    if (focus) tabs[i].focus();
    showClaim(items[i], i);
  };
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => select(i, false));
    t.addEventListener("keydown", (e) => {
      const n = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
      if (n) { e.preventDefault(); select((i + n + tabs.length) % tabs.length, true); }
      if (e.key === "Home") { e.preventDefault(); select(0, true); }
      if (e.key === "End") { e.preventDefault(); select(tabs.length - 1, true); }
    });
  });
  select(0, false);
}

function quoteBlock(ev, { small = false } = {}) {
  const bad = state.unverified.has(ev.evidence_id) || ev.quote_verified === false;
  return `<figure class="quote${small ? " sm" : ""}">
      <blockquote>${esc(ev.quote)}</blockquote>
      <figcaption>
        <span class="paper">${esc(ev.paper_title || ev.paper_id)}</span>
        ${bad ? `<span class="verified unverified">${icon("warn")}Unverified quote, blocks export</span>`
              : `<span class="verified">${icon("check")}Verified quote</span>`}
        ${ev.abstract_only ? `<span class="badge b-plain">Abstract only</span>` : ""}
        <span class="mono">chars ${ev.char_start}–${ev.char_end}</span>
      </figcaption>
    </figure>`;
}

function showClaim(a, i) {
  const panel = $("#claim-panel");
  panel.setAttribute("aria-labelledby", `tab-${i}`);
  const label = shownLabel(a);
  const lead = a.anticipating_papers?.[0];
  const ev = (lead && a.evidence.find((e) => e.paper_id === lead.paper_id)) || a.evidence[0];
  const gapLinks = (a.aligned_gap_ids || []).filter((g) => state.gaps.has(g))
    .map((g) => `<button class="linkish" data-gap="${esc(g)}">${esc(state.gaps.get(g).source_paper.title)}</button>`).join(", ");
  panel.innerHTML = `
    <div class="cp-top">${badge(label, ANTICIPATION, "lg")}</div>
    <p class="cp-claim">${esc(a.claim)}</p>
    ${ev ? `<div><p class="eyebrow">Closest verified quote</p>${quoteBlock(ev)}</div>`
         : `<p class="subtle">No qualifying quote was found in the papers searched.</p>`}
    ${a.reason_codes?.length ? `<div><p class="eyebrow">Why this label</p><ul class="reasons">${a.reason_codes.map((r) => `<li>${esc(plainReason(r))}</li>`).join("")}</ul></div>` : ""}
    <dl class="facts">
      <dt>Gap alignment</dt><dd>${esc(ALIGNMENT[a.gap_alignment] || a.gap_alignment)} <span class="mono">${esc(a.gap_alignment)}</span>${gapLinks ? ` · ${gapLinks}` : ""}</dd>
      <dt>Outcome</dt><dd>${esc(OUTCOME[a.gap_outcome] || a.gap_outcome)} <span class="mono">${esc(a.gap_outcome)}</span></dd>
      <dt>Searched</dt><dd>${esc((a.search_scope || "").replace(/^UNDETERMINED:\s*/, ""))}</dd>
    </dl>
    ${a.closest_work?.length ? `<div><p class="eyebrow">Closest work</p><ul class="closest">${a.closest_work.map((p) => `<li>${esc(p.title)}</li>`).join("")}</ul>
      <p class="subtle" style="margin:6px 0 0">${esc(a.closest_work_note || "")}</p></div>` : ""}`;
  panel.querySelectorAll("[data-gap]").forEach((b) => b.addEventListener("click", () => openDrawer(b.dataset.gap, b)));
  // replay the entrance motion on each switch
  panel.style.animation = "none"; void panel.offsetWidth; panel.style.animation = "";
}

/* ---------- timeline ---------- */

function renderTimeline() {
  const gaps = [...state.gaps.values()].sort((a, b) => a.t0.localeCompare(b.t0) || a.status.localeCompare(b.status));
  const host = $("#timeline");
  host.querySelector(".sk")?.remove();
  if (!gaps.length) { host.insertAdjacentHTML("beforeend", `<p class="tl-empty">No gaps were verified for this idea.</p>`); return; }

  const asOf = state.job.as_of;
  const startYear = Math.min(...gaps.map((g) => +g.t0.slice(0, 4)));
  const t = (iso) => Date.parse(iso + "T00:00:00Z");
  const t0 = Date.UTC(startYear, 0, 1), t1 = t(asOf);
  const pct = (iso) => 2 + 90 * (t(iso) - t0) / (t1 - t0);   // as-of sits at 92%

  // filters with real counts
  const counts = {};
  gaps.forEach((g) => { counts[g.status] = (counts[g.status] || 0) + 1; });
  const order = ["OPEN", "PARTIALLY_ADDRESSED", "CLOSED", "UNDETERMINED"].filter((s) => counts[s]);
  $("#filters").innerHTML = order.map((s) => `<button class="filter b-${GAP_STATUS[s].cls}" aria-pressed="true" data-s="${s}">
      ${icon(GAP_STATUS[s].icon)}<span>${s}</span><span class="n">${counts[s]}</span></button>`).join("");

  const years = [];
  for (let y = startYear; Date.UTC(y, 0, 1) <= t1; y++) years.push(y);
  const grid = document.createElement("div");
  grid.className = "tl-grid";
  grid.innerHTML = `
    <div class="axis" aria-hidden="true"><div></div><div class="axis-track">
      ${years.map((y) => `<span class="yr" style="left:${pct(`${y}-01-01`)}%">${y}</span>`).join("")}</div></div>
    <div class="lanes" id="lanes">
      <div class="gridlines" aria-hidden="true">
        ${years.map((y) => `<i style="left:${pct(`${y}-01-01`)}%"></i>`).join("")}
        <i class="asof" style="left:${pct(asOf)}%"></i>
        <span class="asof-l" style="left:${pct(asOf)}%">as of ${esc(fmtDay(asOf))}</span>
      </div>
      ${gaps.map((g, i) => lane(g, i, pct, asOf)).join("")}
    </div>
    <div class="tl-foot" aria-hidden="true">
      <span class="key"><i></i>Source paper states the gap</span>
      <span class="key">Line style follows the verdict: solid open, half-filled partial, dashed undetermined</span>
    </div>`;
  host.append(grid);

  grid.querySelectorAll(".lane").forEach((b) => b.addEventListener("click", () => openDrawer(b.dataset.gap, b)));
  $("#filters").querySelectorAll(".filter").forEach((f) => f.addEventListener("click", () => {
    const on = f.getAttribute("aria-pressed") !== "true";
    f.setAttribute("aria-pressed", on);
    grid.querySelectorAll(`.lane[data-status="${f.dataset.s}"]`).forEach((l) => { l.hidden = !on; });
  }));
}

function lane(g, i, pct, asOf) {
  const st = GAP_STATUS[g.status] || GAP_STATUS.UNDETERMINED;
  const a = pct(g.t0), b = pct(asOf);
  const d = `--d:${i * 60}ms`;
  const label = g.invalid_at_source ? `${icon("struck")}<span>invalid at source</span>` : "";
  return `<button class="lane" data-gap="${esc(g.gap_id)}" data-status="${esc(g.status)}" aria-expanded="false"
      aria-label="${esc(`${g.source_paper.title}. Gap stated ${fmtDay(g.t0)}. Verdict ${g.status} as of ${fmtDay(asOf)}. Open evidence.`)}"
      title="Stated ${esc(fmtDay(g.t0))} · ${esc(g.status)} as of ${esc(fmtDay(asOf))}">
      <span class="lane-label"><span class="lane-paper">${esc(g.source_paper.title)}</span>
        <span class="lane-gap">${esc(g.statement)}</span></span>
      <span class="lane-track">
        <span class="seg ${st.cls}" style="left:${a}%;width:${b - a}%;${d}"></span>
        <span class="src" style="left:${a}%;${d}"></span>
        <span class="src-date" style="left:${a}%;${d}">${esc(fmtMonth(g.t0))}</span>
        <span class="end" style="left:${b}%;${d}">${badge(g.status, GAP_STATUS)}${label ? `<span class="badge b-plain">${label}</span>` : ""}</span>
      </span></button>`;
}

/* ---------- drawer ---------- */

function coverageLine(g) {
  try {
    const c = JSON.parse(g.coverage_notes || "{}").coverage || {};
    const per = Object.values(c.passages_per_condition || {});
    const parts = [];
    if (c.papers_at_as_of != null) parts.push(`${c.papers_at_as_of} papers available by the as-of date`);
    if (c.full_text_papers != null) parts.push(`${c.full_text_papers} with full text`);
    if (c.sources_used != null) parts.push(`${c.sources_used} discovery sources`);
    if (per.length) parts.push(`${Math.min(...per)}–${Math.max(...per)} passages read per condition`);
    const skips = (c.affecting_skips || []).length;
    return `Searched ${parts.join(", ")}.${skips ? ` ${skips} skipped source(s) affected coverage.` : ""} Search rounds: ${g.search_rounds}.`;
  } catch { return "Coverage was not recorded."; }
}

function openDrawer(gapId, trigger) {
  const g = state.gaps.get(gapId);
  if (!g) return;
  state.lastTrigger = trigger;
  document.querySelectorAll(".lane[aria-expanded='true']").forEach((l) => l.setAttribute("aria-expanded", "false"));
  if (trigger?.classList.contains("lane")) trigger.setAttribute("aria-expanded", "true");
  const conds = g.conditions.map((c) => `
    <article class="cond">
      <div class="cond-h"><span class="cond-t">${esc(c.text)}</span>${badge(c.state, CONDITION_STATE)}</div>
      <div class="cond-meta"><span class="badge b-plain">Adequacy ${esc(c.adequacy)}</span><span class="badge b-plain">Strength ${esc(c.evidence_strength)}</span></div>
      ${c.reason_codes?.length ? `<ul class="reasons">${c.reason_codes.map((r) => `<li>${esc(plainReason(r))}</li>`).join("")}</ul>` : ""}
      ${(c.support || []).map((e) => quoteBlock(e, { small: true })).join("")}
      ${c.counter_ids?.length ? `<p class="subtle">${c.counter_ids.length} contradicting item(s) kept with this condition.</p>` : ""}
    </article>`).join("");
  $("#drawer-body").innerHTML = `
    <div class="dr-top">
      <div>
        <p class="eyebrow">Gap · <span class="mono">${esc(g.gap_id)}</span></p>
        <div class="cp-top">${badge(g.status, GAP_STATUS, "lg")}${g.invalid_at_source ? `<span class="badge b-plain">${icon("struck")}invalid_at_source</span>` : ""}</div>
        <h2 id="drawer-h">${esc(g.source_paper.title)}</h2>
        <p class="subtle" style="margin:4px 0 0">Stated ${esc(fmtDay(g.t0))} · verdict as of ${esc(fmtDay(g.as_of))} · rules ${esc(g.rule_version)}</p>
      </div>
      <button class="close" id="drawer-close" aria-label="Close evidence"><svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M3.5 3.5l9 9M12.5 3.5l-9 9" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg></button>
    </div>
    <section class="dr-sec"><h3>The gap, as its source states it</h3>
      ${g.source_quotes.map((e) => quoteBlock(e)).join("") || `<p class="subtle">No source quote.</p>`}</section>
    <section class="dr-sec"><h3>Closure conditions (frozen before the search)</h3><div class="conds">${conds}</div></section>
    <section class="dr-sec"><h3>Search coverage</h3><p class="coverage">${esc(coverageLine(g))}</p></section>`;
  const drawer = $("#drawer"), scrim = $("#scrim");
  drawer.hidden = false; scrim.hidden = false;
  requestAnimationFrame(() => { drawer.classList.add("on"); scrim.classList.add("on"); });
  drawer.scrollTop = 0;
  $("#drawer-close").focus();
}

function closeDrawer() {
  const drawer = $("#drawer"), scrim = $("#scrim");
  if (drawer.hidden) return;
  drawer.classList.remove("on"); scrim.classList.remove("on");
  const done = () => { drawer.hidden = true; scrim.hidden = true; };
  matchMedia("(prefers-reduced-motion: reduce)").matches ? done() : setTimeout(done, 290);
  document.querySelectorAll(".lane[aria-expanded='true']").forEach((l) => l.setAttribute("aria-expanded", "false"));
  state.lastTrigger?.focus();
}

document.addEventListener("click", (e) => { if (e.target.closest("#drawer-close") || e.target.id === "scrim") closeDrawer(); });
document.addEventListener("keydown", (e) => {
  const drawer = $("#drawer");
  if (drawer.hidden) return;
  if (e.key === "Escape") { e.preventDefault(); closeDrawer(); }
  if (e.key === "Tab") {           // keep focus inside the open drawer
    const f = [...drawer.querySelectorAll("button, [href], [tabindex]:not([tabindex='-1'])")];
    if (!f.length) return;
    if (e.shiftKey && document.activeElement === f[0]) { e.preventDefault(); f.at(-1).focus(); }
    else if (!e.shiftKey && document.activeElement === f.at(-1)) { e.preventDefault(); f[0].focus(); }
  }
});

/* ---------- feasibility ---------- */

function renderFeasibility() {
  const host = $("#feasibility");
  host.querySelector(".sk")?.remove();
  const dims = section("Feasibility");
  if (!dims.length) { host.insertAdjacentHTML("beforeend", `<p class="subtle">Feasibility was not assessed in this run.</p>`); return; }
  const ratingCls = { SUPPORTED_BY_FACTS: "b-closed", HYPOTHESIS_ONLY: "b-plain", NOT_ASSESSED: "b-undet" };
  host.insertAdjacentHTML("beforeend", `<div class="dims">${dims.map((d) => {
    const facts = d.items.filter((x) => x.label === "FACT").length;
    const hyps = d.items.filter((x) => x.label === "HYPOTHESIS").length;
    return `<details class="dim">
      <summary><span class="dim-name">${esc(d.dimension)}</span>
        <span class="badge ${ratingCls[d.rating] || "b-plain"}">${esc(FEASIBILITY_RATING[d.rating] || d.rating)}</span>
        <span class="dim-why">${facts} fact${facts === 1 ? "" : "s"}, ${hyps} hypothes${hyps === 1 ? "is" : "es"}</span>
        <svg class="chev" viewBox="0 0 16 16" aria-hidden="true"><path d="M6 3.5L10.5 8 6 12.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
      </summary>
      <ul class="items">${d.items.map((x) => `<li class="item"><span class="lab ${esc(x.label)}">${esc(x.label)}</span>
        <span>${esc(x.text)}${x.measurement ? `<span class="src-line">Measured: ${esc(x.measurement.value)} ${esc(x.measurement.unit)} · ${esc(x.measurement.how)}</span>` : ""}
          ${x.reason ? `<span class="src-line">${esc(x.reason)}</span>` : ""}</span></li>`).join("")}</ul>
    </details>`;
  }).join("")}</div>`);
}

/* ---------- limits ---------- */

function renderLimits() {
  const host = $("#limits");
  host.querySelector(".sk")?.remove();
  const items = section("Limits and unverified items");
  const rows = items.map((it) => {
    if (it.kind === "undetermined_gap" && state.gaps.has(it.gap_id)) {
      const g = state.gaps.get(it.gap_id);
      const codes = [...new Set(g.conditions.filter((c) => c.state === "UNDETERMINED").flatMap((c) => c.reason_codes)
        .filter((r) => r !== "strength_not_applicable"))];
      return `<li><button class="lim-row" data-gap="${esc(g.gap_id)}">${badge("UNDETERMINED", GAP_STATUS)}
        <span><span class="lim-t">${esc(g.source_paper.title)}</span>
        <span class="lim-r" style="display:block">${esc(codes.map(plainReason).join(" ") || "The evidence or coverage was not enough for a decision.")}</span></span></button></li>`;
    }
    return `<li><div class="lim-row static"><span class="badge b-plain">${esc((it.kind || "note").replaceAll("_", " "))}</span>
      <span class="lim-r" style="font-size:var(--t-14)">${esc(it.text || "")}</span></div></li>`;
  });
  host.insertAdjacentHTML("beforeend", rows.length ? `<ul class="lim">${rows.join("")}</ul>` : `<p class="subtle">Nothing was left undetermined.</p>`);
  host.querySelectorAll("[data-gap]").forEach((b) => b.addEventListener("click", () => openDrawer(b.dataset.gap, b)));
}

function renderFoot() {
  const r = state.report;
  const rules = new Set([...state.gaps.values()].map((g) => g.rule_version));
  section("Alignment").forEach((a) => rules.add(a.rules_version));
  const ok = r.export_allowed && !state.unverified.size;
  $("#runfoot").innerHTML = `
    <span>${ok ? `<span class="ok">${icon("check")} Export allowed</span>` : `<span class="blocked">Export blocked: ${esc(r.export_message)}</span>`}
      · ${(r.citation_checks || []).length} quotes checked, ${state.unverified.size} unverified
      · ${(r.wording_violations || []).length} wording issues</span>
    <span>Run <span class="mono">${esc(r.run_id)}</span> · rules ${[...rules].map(esc).join(", ")}</span>`;
}

load();
