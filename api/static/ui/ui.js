// Shared UI pieces: header, drawer, quotes with their passages, small formatters.
import { esc, icon } from "./vocab.js";

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
export const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

const utc = (iso) => new Date(iso + "T00:00:00Z");
export const fmtDay = (iso) => iso ? utc(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" }) : "";
export const fmtMonth = (iso) => iso ? utc(iso).toLocaleDateString("en-GB", { month: "short", year: "numeric", timeZone: "UTC" }) : "";
export const plural = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;
export const fmtNum = (n) => Number(n).toLocaleString("en-GB");

export function fmtElapsed(s) {
  s = Math.max(0, Math.round(s || 0));
  const m = Math.floor(s / 60);
  return m ? `${m} min ${String(s % 60).padStart(2, "0")} s` : `${s} s`;
}

export const section = (report, title) => report.sections.find((s) => s.title === title)?.items || [];

/* ---------- header ---------- */

export function setHeader({ jobId = null, job = null, active = null } = {}) {
  const nav = $("#nav"), meta = $("#runmeta");
  nav.innerHTML = jobId && job?.status === "finished" ? [
    ["results", "Results"], ["report", "Report"], ["evidence", "Full evidence"],
  ].map(([r, label]) => `<a href="#/${r}/${esc(jobId)}" ${active === r ? 'aria-current="page"' : ""}>${label}</a>`).join("") : "";
  if (!job) { meta.innerHTML = ""; return; }
  const kind = job.mode === "stored" ? ["replay", icon("replay"), "Replay of a stored run"]
    : job.mode === "offline" ? ["replay", icon("replay"), "Offline re-run from cache"]
    : job.mode === "mock" ? ["mock", icon("warn"), "Mock data, never exported"]
      : null;  // live runs show no chip (the page heading already says "Live run")
  meta.innerHTML = `
    ${kind ? `<span class="chip ${kind[0]}">${kind[1]}<span>${kind[2]}</span></span>` : ""}
    <button class="iconbtn" id="info-btn" aria-expanded="false" aria-controls="info-pop" aria-label="Run details">${icon("info")}</button>
    <div class="pop" id="info-pop" role="group" aria-label="Run details" hidden>
      <dl>
        <dt>Idea</dt><dd>${esc(job.idea_id || "typed idea")}</dd>
        <dt>As of</dt><dd>${esc(fmtDay(job.as_of))}</dd>
        <dt>Snapshot</dt><dd class="mono">${esc(job.snapshot || "none (mock corpus)")}</dd>
        <dt>Run</dt><dd class="mono">${esc(job.run_id || job.job_id)}</dd>
        <dt>Profile</dt><dd>${esc(job.profile)}</dd>
      </dl>
    </div>`;
  const btn = $("#info-btn"), pop = $("#info-pop");
  const show = (on) => { pop.hidden = !on; btn.setAttribute("aria-expanded", on); };
  btn.addEventListener("click", (e) => { e.stopPropagation(); show(pop.hidden); });
  document.addEventListener("click", (e) => { if (!e.target.closest("#info-pop")) show(false); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !pop.hidden) { show(false); btn.focus(); } });
}

/* ---------- quotes and passages (P-UI-2) ---------- */

export function isUnverified(ctx, ev) {
  return ctx.unverified.has(ev.evidence_id) || ev.quote_verified === false;
}

export function verifiedMark(ctx, ev) {
  return isUnverified(ctx, ev)
    ? `<span class="verified unverified">${icon("warn")}Unverified quote, blocks export</span>`
    : `<span class="verified">${icon("check")}Verified quote</span>`;
}

/** A short quote with its paper and the verified marker (cards). */
export function quoteShort(ctx, ev) {
  return `<figure class="quote short">
      <blockquote>${esc(ev.quote)}</blockquote>
      <figcaption><span class="paper">${esc(ev.paper_title || ev.paper_id)}</span>${verifiedMark(ctx, ev)}</figcaption>
    </figure>`;
}

/** The quote inside its stored passage, with the section and an animated highlight (drawer). */
export function quoteInPassage(ctx, ev, { open = false } = {}) {
  const p = ctx.report.passages?.[ev.evidence_id];
  const caption = `<figcaption>
      <span class="paper">${esc(ev.paper_title || ev.paper_id)}</span>${verifiedMark(ctx, ev)}
      ${ev.abstract_only ? `<span class="badge b-plain">Abstract only</span>` : ""}
      <span class="mono">chars ${ev.char_start}–${ev.char_end}</span>
    </figcaption>`;
  if (!p || !p.quote_in_passage) {
    const why = !p ? "The stored passage around this quote could not be read." : "The quote was not found at its offsets in the stored passage.";
    return `<figure class="quote psg"><blockquote>${esc(ev.quote)}</blockquote>${caption}
      <p class="subtle">${why}</p></figure>`;
  }
  const W = 260;
  // Display only: single line breaks from the PDF reflow; blank-line paragraph breaks stay.
  const flow = (t) => t.replace(/([^\n])\n(?!\n)/g, "$1 ");
  const before = flow(p.text.slice(0, p.quote_start)).trimStart(), q = flow(p.text.slice(p.quote_start, p.quote_end)), after = flow(p.text.slice(p.quote_end)).trimEnd();
  const cutB = before.length > W, cutA = after.length > W;
  const ctxB = cutB ? "…" + before.slice(-W).replace(/^\S*\s/, "") : before;
  const ctxA = cutA ? after.slice(0, W).replace(/\s\S*$/, "") + "…" : after;
  const id = "psg-" + ev.evidence_id;
  return `<figure class="quote psg">
      ${p.section ? `<p class="psg-sec">${esc(p.section)}</p>` : ""}
      <div class="psg-text" id="${esc(id)}" data-full="false"><span class="ctx short">${esc(ctxB)}</span><span class="ctx full">${esc(before)}</span><mark class="hl">${esc(q)}</mark><span class="ctx short">${esc(ctxA)}</span><span class="ctx full">${esc(after)}</span></div>
      ${cutB || cutA ? `<button class="linkish psg-more" aria-controls="${esc(id)}" aria-expanded="${open}">Show the whole passage</button>` : ""}
      ${caption}
    </figure>`;
}

export function wirePassages(root) {
  $$(".psg-more", root).forEach((b) => b.addEventListener("click", () => {
    const box = document.getElementById(b.getAttribute("aria-controls"));
    const on = box.dataset.full !== "true";
    box.dataset.full = on;
    b.setAttribute("aria-expanded", on);
    b.textContent = on ? "Show less" : "Show the whole passage";
  }));
  // Animate the highlight once each marked quote scrolls into view.
  const marks = $$("mark.hl", root);
  if (reduced() || !("IntersectionObserver" in window)) { marks.forEach((m) => m.classList.add("on")); return; }
  const io = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (e.isIntersecting) { e.target.classList.add("on"); io.unobserve(e.target); }
  }), { threshold: 0.6 });
  marks.forEach((m) => io.observe(m));
}

/* ---------- drawer ---------- */

let lastTrigger = null;

export function openDrawer(html, trigger) {
  lastTrigger = trigger || document.activeElement;
  $$("[aria-expanded='true'][data-drawer]").forEach((el) => el.setAttribute("aria-expanded", "false"));
  if (trigger?.dataset?.drawer !== undefined) trigger.setAttribute("aria-expanded", "true");
  const drawer = $("#drawer"), scrim = $("#scrim");
  $("#drawer-body").innerHTML = `
    <button class="close" id="drawer-close" aria-label="Close evidence">${icon("close")}</button>${html}`;
  drawer.hidden = false; scrim.hidden = false;
  requestAnimationFrame(() => { drawer.classList.add("on"); scrim.classList.add("on"); });
  drawer.scrollTop = 0;
  wirePassages(drawer);
  $$("details.cond", drawer).forEach((d) => d.addEventListener("toggle", () => wirePassages(d)));
  $("#drawer-close").focus();
  return drawer;
}

export function closeDrawer() {
  const drawer = $("#drawer"), scrim = $("#scrim");
  if (drawer.hidden) return;
  drawer.classList.remove("on"); scrim.classList.remove("on");
  const done = () => { drawer.hidden = true; scrim.hidden = true; };
  reduced() ? done() : setTimeout(done, 290);
  $$("[aria-expanded='true'][data-drawer]").forEach((el) => el.setAttribute("aria-expanded", "false"));
  if (lastTrigger && document.contains(lastTrigger)) lastTrigger.focus();
}

document.addEventListener("click", (e) => {
  if (e.target.closest("#drawer-close") || e.target.id === "scrim") closeDrawer();
});
document.addEventListener("keydown", (e) => {
  const drawer = $("#drawer");
  if (drawer.hidden) return;
  if (e.key === "Escape") { e.preventDefault(); closeDrawer(); return; }
  if (e.key === "Tab") { // keep focus inside the open drawer
    const f = $$("button, [href], summary, [tabindex]:not([tabindex='-1'])", drawer).filter((x) => x.offsetParent !== null);
    if (!f.length) return;
    if (e.shiftKey && document.activeElement === f[0]) { e.preventDefault(); f.at(-1).focus(); }
    else if (!e.shiftKey && document.activeElement === f.at(-1)) { e.preventDefault(); f[0].focus(); }
  }
});

/* ---------- misc ---------- */

export function lensButton(label, attrs = "") {
  return `<button class="lens" data-drawer aria-expanded="false" aria-label="${esc(label)}" title="${esc(label)}" ${attrs}>${icon("lens")}</button>`;
}

export function failure(host, title, detail, actions = "") {
  host.innerHTML = `<div class="wrap"><section class="card failcard" role="alert">
      <h1>${esc(title)}</h1><p>${esc(detail)}</p>${actions}</section></div>`;
}

export function toast(text) {
  const t = $("#toast");
  t.textContent = text; t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, 3200);
}
