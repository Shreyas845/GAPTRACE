// Results screen, reduced density: each card keeps a headline and at most three lines of
// text. Everything else sits behind an evidence icon (the drawer) or on the Full evidence
// page. Nothing here assigns a label: every status is shown as the rules returned it.
import { claimDetail, context, feasibilityDetail, gapDetail, leadEvidence, timelineHelp,
  undeterminedDetail } from "./details.js";
import { $, $$, fmtDay, fmtMonth, lensButton, openDrawer, plural, quoteShort, reduced, section } from "./ui.js";
import { ANTICIPATION, FEASIBILITY_RATING, GAP_STATUS, badge, clip, esc, gapStatus, icon, shownLabel } from "./vocab.js";

const ORDER = ["ANTICIPATED", "PARTIALLY_ANTICIPATED", "NONE_FOUND_IN_SCOPE", "UNDETERMINED"];

export function renderResults(main, report, job, { gap = null } = {}) {
  const ctx = context(report, job);
  const idea = section(report, "Idea")[0] || { text: "", claims: [] };
  const claims = section(report, "Alignment");
  const gaps = [...ctx.gaps.values()].sort((a, b) => a.t0.localeCompare(b.t0) || gapStatus(a).localeCompare(gapStatus(b)));
  const undetGaps = gaps.filter((g) => g.status === "UNDETERMINED").length;
  const unverifiedGaps = gaps.filter((g) => !g.status).length;
  const undetClaims = claims.filter((a) => shownLabel(a) === "UNDETERMINED").length;
  const dims = section(report, "Feasibility");

  const counts = {};
  claims.forEach((a) => { const l = shownLabel(a); counts[l] = (counts[l] || 0) + 1; });
  const headline = claims.length
    ? `${plural(claims.length, "claim")} checked against earlier work in scope: ${ORDER.filter((l) => counts[l]).map((l) => `${counts[l]} ${l}`).join(" · ")}.`
    : "No claims were extracted from the idea.";

  // The report's header notices: the one domain banner first (routing), then any label and
  // the out-of-scope line. Shown as the report states them.
  const notices = (section(report, "Export")[0]?.run?.notices) || [];
  main.innerHTML = `
    <div class="wrap results">
      <h1 class="sr-only">Results</h1>
      ${notices.length ? `<section class="card run-notices" aria-label="About this run">${notices.map((n) => `<p class="run-notice">${esc(n)}</p>`).join("")}</section>` : ""}
      <section class="card idea-card" aria-labelledby="idea-h">
        <p class="eyebrow" id="idea-h">Idea</p>
        <p class="idea-text clamp" id="idea-text">${esc(idea.text)}</p>
        <button class="linkish" id="idea-more" aria-controls="idea-text" aria-expanded="false" hidden>Show full</button>
      </section>

      <section class="card" aria-labelledby="ant-h">
        <header class="card-h"><h2 id="ant-h">Anticipation</h2>${lensButton("Evidence for the selected claim", 'id="ant-lens"')}</header>
        <p class="headline">${esc(headline)}</p>
        <div class="chips" role="tablist" aria-label="Claims">
          ${claims.map((a, i) => `<button class="claim-chip" role="tab" id="ct-${i}" aria-controls="ant-panel" aria-selected="${i === 0}" tabindex="${i === 0 ? 0 : -1}" data-i="${i}" title="${esc(a.claim)}">
            ${badge(shownLabel(a), ANTICIPATION)}<span class="cc-t">${esc(clip(a.claim, 54))}</span></button>`).join("")}
        </div>
        <div class="ant-panel" id="ant-panel" role="tabpanel"></div>
      </section>

      <section class="card tl-card" aria-labelledby="tl-h" id="timeline">
        <header class="card-h">
          <h2 id="tl-h">Gap timeline</h2>
          <div class="filters" role="group" aria-label="Show gaps by status"></div>
          ${lensButton("How to read the timeline and how we searched", 'id="tl-lens"')}
        </header>
        <div class="tl" id="tl"></div>
      </section>

      <div class="row2">
        <section class="card" aria-labelledby="feas-h">
          <header class="card-h"><h2 id="feas-h">Feasibility</h2><span class="advisory">Advisory</span>${lensButton("Feasibility facts and hypotheses", 'id="feas-lens"')}</header>
          <div class="chips">${dims.map((d) => {
            const f = (d.items || []).filter((x) => x.label === "FACT").length;
            const h = (d.items || []).filter((x) => x.label === "HYPOTHESIS").length;
            const counts = d.rating === "NOT_ASSESSED" ? `<span class="na">${esc(FEASIBILITY_RATING.NOT_ASSESSED)}</span>`
              : `<b>${f}</b> ${f === 1 ? "fact" : "facts"} · <b>${h}</b> ${h === 1 ? "hypothesis" : "hypotheses"}`;
            return `<button class="feas-chip" data-drawer aria-expanded="false" data-dim="${esc(d.dimension)}"><span class="fc-n">${esc(d.dimension)}</span>
              <span class="fc-c">${counts}</span></button>`;
          }).join("") || `<p class="body-s">Feasibility was not assessed in this run.</p>`}</div>
        </section>
        <section class="card undet-card" aria-labelledby="und-h">
          <header class="card-h"><h2 id="und-h">Undetermined</h2></header>
          <p class="undet-n"><b>${undetGaps}</b> ${undetGaps === 1 ? "gap" : "gaps"}${undetClaims ? `, <b>${undetClaims}</b> ${undetClaims === 1 ? "claim" : "claims"}` : ""}
            <button class="linkish" id="undet-why" data-drawer aria-expanded="false">Why?</button></p>
          ${unverifiedGaps ? `<p class="body-s nyv">${badge("NOT_YET_VERIFIED", GAP_STATUS)} ${unverifiedGaps} ${unverifiedGaps === 1 ? "gap has" : "gaps have"} no verdict in this run</p>` : ""}
        </section>
      </div>

      <footer class="runfoot">
        <a class="chip export ${report.export_allowed ? "ok" : "blocked"}" href="#/report/${esc(job.job_id)}" title="Open the report">
          ${icon(report.export_allowed ? "check" : "warn")}<span>${esc(report.export_message)}</span></a>
      </footer>
    </div>
    <div class="tip" id="tip" role="tooltip" hidden></div>`;

  // idea clamp
  const ideaP = $("#idea-text"), more = $("#idea-more");
  requestAnimationFrame(() => { if (ideaP.scrollHeight > ideaP.clientHeight + 2) more.hidden = false; });
  more.addEventListener("click", () => {
    const on = ideaP.classList.toggle("clamp") === false;
    more.setAttribute("aria-expanded", on);
    more.textContent = on ? "Show less" : "Show full";
  });

  // anticipation chips (tabs with arrow keys)
  const tabs = $$(".claim-chip");
  let sel = 0;
  const select = (i, focus) => {
    sel = i;
    tabs.forEach((t, k) => { t.setAttribute("aria-selected", k === i); t.tabIndex = k === i ? 0 : -1; });
    if (focus) tabs[i].focus();
    const a = claims[i], ev = leadEvidence(a);
    const panel = $("#ant-panel");
    panel.setAttribute("aria-labelledby", `ct-${i}`);
    panel.innerHTML = ev ? quoteShort(ctx, ev) : `<p class="body-s">No qualifying quote was found in the papers searched.</p>`;
    if (!reduced()) { panel.style.animation = "none"; void panel.offsetWidth; panel.style.animation = ""; }
  };
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => select(i, false));
    t.addEventListener("keydown", (e) => {
      const n = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (n) { e.preventDefault(); select((i + n + tabs.length) % tabs.length, true); }
      if (e.key === "Home") { e.preventDefault(); select(0, true); }
      if (e.key === "End") { e.preventDefault(); select(tabs.length - 1, true); }
    });
  });
  if (claims.length) select(0, false);
  else $("#ant-lens").hidden = true;

  const showGap = (id, trigger) => { const g = ctx.gaps.get(id); if (g) openDrawer(gapDetail(ctx, g), trigger); };
  $("#ant-lens").addEventListener("click", (e) => openDrawer(claimDetail(ctx, claims[sel]), e.currentTarget));
  $("#tl-lens").addEventListener("click", (e) => openDrawer(timelineHelp(ctx), e.currentTarget));
  $("#feas-lens").addEventListener("click", (e) => openDrawer(feasibilityDetail(ctx), e.currentTarget));
  $$(".feas-chip").forEach((b) => b.addEventListener("click", () => {
    openDrawer(feasibilityDetail(ctx, b.dataset.dim), b);
    document.getElementById(`dim-${b.dataset.dim}`)?.scrollIntoView({ block: "start" });
  }));
  $("#undet-why").addEventListener("click", (e) => openDrawer(undeterminedDetail(ctx), e.currentTarget));
  // links inside the drawer to a gap
  $("#drawer").onclick = (e) => {
    const b = e.target.closest("[data-open-gap]");
    if (b) showGap(b.dataset.openGap, $$("[aria-expanded='true'][data-drawer]")[0] || b);
  };

  renderTimeline(ctx, gaps, job, showGap);
  if (gap && ctx.gaps.has(gap)) showGap(gap, document.querySelector(`.row[data-gap="${CSS.escape(gap)}"]`));
}

function renderTimeline(ctx, gaps, job, showGap) {
  const host = $("#tl");
  if (!gaps.length) { host.innerHTML = `<p class="body-s">No gaps were verified for this idea.</p>`; return; }
  const asOf = job.as_of;
  const y0 = Math.min(...gaps.map((g) => +g.t0.slice(0, 4)));
  const ms = (iso) => Date.parse(iso + "T00:00:00Z");
  const t0 = Date.UTC(y0, 0, 1), t1 = ms(asOf);
  const pct = (iso) => Math.max(0, Math.min(100, (100 * (ms(iso) - t0)) / (t1 - t0)));
  const years = [];
  for (let y = y0 + 1; Date.UTC(y, 0, 1) < t1; y++) years.push(y);

  const counts = {};
  gaps.forEach((g) => { counts[gapStatus(g)] = (counts[gapStatus(g)] || 0) + 1; });
  const order = ["OPEN", "PARTIALLY_ADDRESSED", "CLOSED", "UNDETERMINED", "NOT_YET_VERIFIED"].filter((s) => counts[s]);
  const filters = $("#timeline .filters");
  filters.innerHTML = order.map((s) => `<button class="filter b-${GAP_STATUS[s].cls}" aria-pressed="true" data-s="${s}">
      ${icon(GAP_STATUS[s].icon)}<span>${s}</span><span class="n">${counts[s]}</span></button>`).join("");

  host.innerHTML = `
    <div class="tl-axis" aria-hidden="true"><span></span><span class="axis-track">
      <span class="yr" style="left:0">${y0}</span>
      ${years.filter((y) => pct(`${y}-01-01`) < 80).map((y) => `<span class="yr" style="left:${pct(`${y}-01-01`)}%">${y}</span>`).join("")}
      <span class="yr asof-l" style="left:100%">as of ${esc(fmtDay(asOf))}</span></span><span></span></div>
    <div class="rows" role="list">
      ${gaps.map((g, i) => row(ctx, g, i, pct)).join("")}
    </div>`;

  const tip = $("#tip");
  const showTip = (r) => {
    const g = ctx.gaps.get(r.dataset.gap), t = ctx.timeline[g.gap_id];
    tip.innerHTML = `<b>${esc(g.source_paper?.title || "")}</b><span>Stated ${esc(fmtDay(g.t0))} · ${esc(gapStatus(g))}${g.as_of ? ` as of ${esc(fmtDay(g.as_of))}` : ""}</span>
      ${t?.closing_paper ? `<span>Closing paper: ${esc(t.closing_paper.title || "")}, ${esc(fmtDay(t.closing_paper.available_date))}</span>` : ""}`;
    tip.hidden = false;
    const b = r.querySelector(".track").getBoundingClientRect(), tw = tip.offsetWidth;
    tip.style.left = `${Math.min(innerWidth - tw - 12, Math.max(12, b.left + b.width / 2 - tw / 2))}px`;
    tip.style.top = `${b.top + scrollY - tip.offsetHeight - 6}px`;
  };
  const hideTip = () => { tip.hidden = true; };
  $$(".row", host).forEach((r) => {
    r.addEventListener("click", () => showGap(r.dataset.gap, r));
    r.addEventListener("mouseenter", () => showTip(r));
    r.addEventListener("focus", () => showTip(r));
    r.addEventListener("mouseleave", hideTip);
    r.addEventListener("blur", hideTip);
  });
  addEventListener("scroll", hideTip, { passive: true });

  filters.querySelectorAll(".filter").forEach((f) => f.addEventListener("click", () => {
    const on = f.getAttribute("aria-pressed") !== "true";
    f.setAttribute("aria-pressed", on);
    $$(`.row[data-status="${f.dataset.s}"]`, host).forEach((r) => { r.parentElement.hidden = !on; });
  }));

  // Draw the lines when the timeline scrolls into view; the closing marker pulses once.
  const card = $("#timeline");
  if (reduced() || !("IntersectionObserver" in window)) { card.classList.add("drawn"); return; }
  const io = new IntersectionObserver((es) => {
    if (es.some((e) => e.isIntersecting)) { card.classList.add("drawn"); io.disconnect(); }
  }, { threshold: 0.25 });
  io.observe(card);
}

function row(ctx, g, i, pct) {
  const label = gapStatus(g);
  const st = GAP_STATUS[label];
  const t = ctx.timeline[g.gap_id];
  const a = pct(g.t0);
  const close = t?.closing_paper ? pct(t.closing_paper.available_date) : null;
  const aria = `${g.statement}. Source: ${g.source_paper?.title || ""}, stated ${fmtMonth(g.t0)}. ${g.status ? `Verdict ${g.status}` : "No verdict in this run (NOT_YET_VERIFIED)"}. Open the evidence.`;
  return `<div role="listitem"><button class="row" data-drawer aria-expanded="false" data-gap="${esc(g.gap_id)}" data-status="${esc(label)}"
      style="--d:${i * 70}ms" aria-label="${esc(aria)}">
      <span class="stmt">${esc(g.statement)}</span>
      <span class="track">
        ${g.status ? `<span class="seg ${st.cls}" style="left:${a}%;width:${100 - a}%"></span>` : ""}
        <span class="src" style="left:${a}%"></span>
        ${close != null ? `<span class="closer" style="left:${close}%"></span>` : ""}
      </span>
      <span class="end">${badge(label, GAP_STATUS)}${g.invalid_at_source ? `<span class="badge b-plain" title="invalid_at_source">${icon("struck")}</span>` : ""}</span>
      <span class="lens-i" aria-hidden="true">${icon("lens")}</span>
    </button></div>`;
}
