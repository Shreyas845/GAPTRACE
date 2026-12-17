// Full evidence page (own route): every claim and gap with all its evidence, the limits, and
// the method and evaluation basis. This is where the text moved off the Results cards lives.
import { claimDetail, context, gapDetail, undeterminedDetail } from "./details.js";
import { $, $$, fmtDay, fmtNum, section, wirePassages } from "./ui.js";
import { esc } from "./vocab.js";

const TABS = [["anticipation", "Anticipation"], ["gaps", "Gaps"], ["limits", "Limits"], ["method", "Method"]];

export function renderEvidence(main, report, job, tab = "anticipation") {
  const ctx = context(report, job);
  if (!TABS.some(([k]) => k === tab)) tab = "anticipation";
  main.innerHTML = `
    <div class="wrap evidence">
      <header class="ev-head"><h1 class="h-md">Full evidence</h1>
        <div class="tabs" role="tablist" aria-label="Evidence sections">
          ${TABS.map(([k, label]) => `<button role="tab" id="tab-${k}" aria-controls="ev-panel" data-k="${k}" aria-selected="${k === tab}" tabindex="${k === tab ? 0 : -1}">${label}</button>`).join("")}
        </div></header>
      <section class="ev-panel" id="ev-panel" role="tabpanel" tabindex="0"></section>
    </div>`;
  const tabs = $$(".tabs [role=tab]");
  const show = (k, focus) => {
    tabs.forEach((t) => { const on = t.dataset.k === k; t.setAttribute("aria-selected", on); t.tabIndex = on ? 0 : -1; if (on && focus) t.focus(); });
    const panel = $("#ev-panel");
    panel.setAttribute("aria-labelledby", `tab-${k}`);
    panel.innerHTML = VIEWS[k](ctx);
    wirePassages(panel);
    history.replaceState(null, "", `#/evidence/${job.job_id}/${k}`);
  };
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => show(t.dataset.k, false));
    t.addEventListener("keydown", (e) => {
      const n = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (n) { e.preventDefault(); show(tabs[(i + n + tabs.length) % tabs.length].dataset.k, true); }
    });
  });
  $("#ev-panel").addEventListener("click", (e) => {
    const b = e.target.closest("[data-open-gap]");
    if (!b) return;
    show("gaps", false);
    document.getElementById(`gap-${b.dataset.openGap}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
  });
  show(tab, false);
}

const VIEWS = {
  anticipation(ctx) {
    const idea = section(ctx.report, "Idea")[0] || {};
    const claims = section(ctx.report, "Alignment");
    return `
      <article class="card ev-item">
        <p class="eyebrow">Idea${ctx.job.idea_id ? " · " + esc(ctx.job.idea_id) : ""}</p>
        <p class="idea-full">${esc(idea.text || "")}</p>
        <dl class="facts">
          <dt>Claims</dt><dd>${(idea.claims || []).length} extracted (E1)</dd>
          <dt>Domain</dt><dd>${(idea.domain_labels || []).map((d) => esc(d.label || d)).join(", ") || "unknown"}</dd>
          ${idea.target_problems?.length ? `<dt>Targets</dt><dd>${idea.target_problems.map(esc).join("; ")}</dd>` : ""}
          ${idea.ambiguity_flags?.length ? `<dt>Ambiguity</dt><dd>${idea.ambiguity_flags.map((f) => esc(typeof f === "string" ? f : JSON.stringify(f))).join("; ")}</dd>` : ""}
        </dl>
      </article>
      ${claims.map((a) => `<article class="card ev-item">${claimDetail(ctx, a, { heading: "h2" }).replace('id="drawer-h"', "")}</article>`).join("")
        || `<p class="body-s">No claims were assessed.</p>`}`;
  },
  gaps(ctx) {
    const gaps = [...ctx.gaps.values()].sort((a, b) => a.t0.localeCompare(b.t0));
    return gaps.map((g) => `<article class="card ev-item" id="gap-${esc(g.gap_id)}">${gapDetail(ctx, g, { heading: "h2", open: true }).replace('id="drawer-h"', "")}</article>`).join("")
      || `<p class="body-s">No gaps were verified for this idea.</p>`;
  },
  limits(ctx) {
    const items = section(ctx.report, "Limits and unverified items").filter((it) => !["method", "evaluation_basis"].includes(it.kind));
    return `
      <article class="card ev-item">${undeterminedDetail(ctx).replace('id="drawer-h"', "")}</article>
      <article class="card ev-item"><h2 class="dt-title">Limits as reported</h2>
        <ul class="lim">${items.map((it) => `<li><span class="badge b-plain">${esc((it.kind || "note").replaceAll("_", " "))}</span><span class="body-s">${esc(it.text || "")}</span></li>`).join("")
          || `<li class="body-s">No limits were reported.</li>`}</ul></article>`;
  },
  method(ctx) {
    const lim = section(ctx.report, "Limits and unverified items");
    const method = lim.filter((it) => it.kind === "method");
    const basis = lim.filter((it) => it.kind === "evaluation_basis");
    const land = section(ctx.report, "Landscape")[0] || {};
    const snap = land.snapshot || {};
    const rules = new Set([...ctx.gaps.values()].map((g) => g.rule_version));
    section(ctx.report, "Alignment").forEach((a) => rules.add(a.rules_version));
    const enr = ctx.report.enrichment || {};
    const kv = (o) => Object.entries(o || {}).map(([k, v]) => `${esc(k)}: ${fmtNum(v)}`).join(" · ");
    return `
      <article class="card ev-item"><h2 class="dt-title">Method</h2>
        ${method.map((m) => `<p class="body">${esc(m.text)}</p>`).join("")}
        <dl class="facts">
          <dt>Rules</dt><dd>${[...rules].filter(Boolean).map((r) => `<span class="mono">${esc(r)}</span>`).join(", ")}</dd>
          <dt>Run</dt><dd class="mono">${esc(ctx.report.run_id)}</dd>
          <dt>Report</dt><dd class="mono">${esc(ctx.report.report_id)}</dd>
          <dt>As of</dt><dd>${esc(fmtDay(ctx.job.as_of))}</dd>
          <dt>Snapshot</dt><dd class="mono">${esc(ctx.job.snapshot || "")}</dd>
          <dt>Profile</dt><dd>${esc(ctx.job.profile)}</dd>
          <dt>UI fields</dt><dd><span class="mono">${esc(enr.version || "")}</span>${enr.note ? ` · ${esc(enr.note)}` : ""}: closing paper and passages are read from stored records and assign no status.</dd>
        </dl></article>
      <article class="card ev-item"><h2 class="dt-title">Evaluation basis</h2>
        ${basis.map((b) => `<p class="body">${esc(b.text)}</p>`).join("") || `<p class="body-s">No evaluation basis was reported.</p>`}</article>
      <article class="card ev-item"><h2 class="dt-title">Landscape (E3)</h2>
        ${snap.label ? `<p class="body-s"><b>${esc(snap.label)}</b></p>` : ""}
        <dl class="facts">
          <dt>Papers by role</dt><dd>${kv(land.papers_by_role)}</dd>
          <dt>Papers by year</dt><dd>${kv(land.papers_by_year)}</dd>
          <dt>Papers matched in this run (all roles)</dt><dd>${kv(land.coverage)}</dd>
          ${snap.snapshot_id ? `<dt>Snapshot</dt><dd><span class="mono">${esc(snap.snapshot_id)}</span> · ${fmtNum(snap.papers)} papers in snapshot (${fmtNum(snap.gold_forced_papers ?? 0)} gold-forced) · version <span class="mono">${esc(snap.version)}</span></dd>` : ""}
          ${snap.source_mix ? `<dt>Sources</dt><dd>${kv(snap.source_mix)}</dd>` : ""}
          ${snap.open_access ? `<dt>Open access</dt><dd>${fmtNum(snap.open_access.papers)} papers (${Math.round(100 * snap.open_access.share)}%), ${esc(snap.open_access.definition || "")}</dd>` : ""}
          ${snap.top_terms_tfidf ? `<dt>Top terms</dt><dd>${snap.top_terms_tfidf.map((t) => esc(t.term)).join(", ")}</dd>` : ""}
        </dl></article>`;
  },
};
