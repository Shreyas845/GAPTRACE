// Live run screen: the pipeline strip (E1-E8 in run order), the "Now" card and a keyed live
// feed. It polls GET /api/runs/{id}, so a reload reconnects to the same job. Numbers come only
// from the run's own report: for a live run when it is ready, for a stored replay once the
// step that produced each number is done. Nothing is estimated.
import * as api from "./api.js";
import { $, fmtElapsed, fmtNum, failure, plural, reduced, section, setHeader } from "./ui.js";
import { esc, icon } from "./vocab.js";

const NODES = [
  { e: "E1", name: "Idea", steps: ["e1_idea"] },
  { e: "E2", name: "Discovery", steps: ["e2_discover"] },
  { e: "E4", name: "Evidence", steps: ["e4_extract"] },
  { e: "E5", name: "Gaps and verification", steps: ["e5_form", "e2_closure", "e4_closure", "e5_verify"] },
  { e: "E3", name: "Landscape", steps: ["e3_landscape"] },
  { e: "E6", name: "Alignment", steps: ["e6_align"] },
  { e: "E7", name: "Feasibility", steps: ["e7_feasibility"] },
  { e: "E8", name: "Report", steps: ["e8_report"] },
];

// What each step does, in plain words (shown in the "Now" card while it runs).
const PLAIN = {
  e1_idea: "Turning the idea into claims and search queries.",
  e2_discover: "Searching the corpus snapshot for papers related to the idea.",
  e2_corpus: "The idea is outside the collected domains, so a corpus for its topic is being built from OpenAlex, Semantic Scholar and arXiv. This takes several minutes.",
  e4_extract: "Reading those papers and extracting quotes, each checked against the source text.",
  e5_form: "Finding gaps the papers state and freezing the conditions that would close them.",
  e2_closure: "Collecting later papers that could close each gap.",
  e4_closure: "Extracting quotes from those later papers.",
  e5_verify: "Checking each gap's conditions against the quotes with fixed rules.",
  e3_landscape: "Describing the snapshot: papers by year and by role.",
  e6_align: "Comparing each claim of the idea with the closest earlier work.",
  e7_feasibility: "Listing measured facts and sourced figures for feasibility.",
  e8_report: "Writing the report and checking whether it may be exported.",
};

// The four counters and the step after which the run's own data holds each number.
const COUNTERS = [
  { k: "found", label: "Papers found", after: "e2_discover" },
  { k: "read", label: "Papers read", after: "e4_extract" },
  { k: "quotes", label: "Quotes verified", after: "e8_report" },
  { k: "gaps", label: "Gaps checked", after: "e5_verify" },
];

let timer = 0, flow = null, alive = false;

export function leaveLive() {
  alive = false;
  document.body.classList.remove("on-live");
  clearTimeout(timer);
  flow?.stop();
  flow = null;
}

/** Real counts per node from the report; null where the report has none. */
function countsFrom(report) {
  const land = section(report, "Landscape")[0] || {};
  const cov = land.coverage || {};
  const idea = section(report, "Idea")[0] || {};
  const gaps = section(report, "Gap verdicts");
  const claims = section(report, "Alignment");
  const dims = section(report, "Feasibility");
  const checks = report.citation_checks || [];
  const verified = checks.filter((c) => c.quote_verified).length;
  const read = (cov.documents_with_full_text ?? 0) + (cov.documents_abstract_only ?? 0);
  return {
    E1: { n: (idea.claims || []).length, text: plural((idea.claims || []).length, "claim") },
    E2: cov.papers != null ? { n: cov.papers, text: `${fmtNum(cov.papers)} papers found` } : null,
    E4: { n: read, text: `${fmtNum(read)} papers read`, sub: `${verified}/${checks.length} quotes verified` },
    E5: { n: gaps.length, text: `${plural(gaps.length, "gap")} checked`,
      sub: gaps.some((g) => !g.status) ? `${gaps.filter((g) => !g.status).length} without a verdict` : null },
    E3: land.snapshot ? { pass: true, text: `${fmtNum(land.snapshot.papers)} snapshot papers described` } : null,
    E6: { n: claims.length, text: `${plural(claims.length, "claim")} aligned` },
    E7: { pass: true, text: `${plural(dims.length, "dimension")}, advisory` },
    E8: { pass: true, text: report.export_allowed ? "Export allowed" : "Export blocked" },
  };
}

/** The four "Now" counters from the report (the run's own data). */
function countersFrom(report) {
  const land = section(report, "Landscape")[0] || {};
  const cov = land.coverage || {};
  const gaps = section(report, "Gap verdicts");
  const checks = report.citation_checks || [];
  const read = cov.documents_with_full_text != null || cov.documents_abstract_only != null
    ? (cov.documents_with_full_text ?? 0) + (cov.documents_abstract_only ?? 0) : null;
  const decided = gaps.filter((g) => g.status).length;
  return {
    found: cov.papers != null ? { v: fmtNum(cov.papers) } : null,
    read: read != null ? { v: fmtNum(read) } : null,
    quotes: { v: fmtNum(checks.filter((c) => c.quote_verified).length), of: checks.length },
    gaps: { v: fmtNum(decided), of: decided < gaps.length ? gaps.length : null },
  };
}

function nodeState(node, job) {
  const done = node.steps.filter((s) => job.steps_done.includes(s)).length;
  if (done === node.steps.length) return "done";
  if (node.steps.includes(job.step) && job.status === "running") return "active";
  // Routing builds a topic corpus before E2 discovery (not a workflow node of its own).
  if (job.step === "e2_corpus" && node.e === "E2" && job.status === "running") return "active";
  return done ? "active" : "todo";
}

const setText = (el, text) => { if (el.textContent !== text) el.textContent = text; };

/** Lines that say nothing about the run (none are sent today) never become feed rows. */
const quiet = (line) => /no event in the run log/i.test(line);

export async function renderLive(main, jobId) {
  leaveLive();
  alive = true;
  document.body.classList.add("on-live");
  setHeader();
  main.innerHTML = `
    <section class="live wrap" aria-labelledby="live-h">
      <div class="live-top">
        <p class="eyebrow" id="live-kind">Run</p>
        <h1 id="live-h" class="status-line" aria-live="polite">Connecting to the run…</h1>
        <p class="live-sub" id="live-sub"></p>
      </div>
      <div class="live-grid">
        <div class="live-main">
          <div class="card strip-card">
            <div class="strip" id="strip">
              <canvas class="flow" id="flow" aria-hidden="true"></canvas>
              <ol class="nodes" id="nodes">${NODES.map((n, i) => `
                <li class="node todo" data-i="${i}">
                  <span class="pip"><span class="pip-in"></span></span>
                  <span class="n-e">${n.e}</span>
                  <span class="n-name">${esc(n.name)}</span>
                  <span class="n-count" data-e="${n.e}"></span>
                  ${n.steps.length > 1 ? `<span class="n-sub" aria-hidden="true">${n.steps.map((s) => `<i data-s="${s}"></i>`).join("")}</span>` : ""}
                </li>`).join("")}</ol>
            </div>
          </div>
          <div class="live-actions" id="live-actions">
            <a class="primary big" id="open-results" aria-disabled="true">Open the results ${icon("arrow")}</a>
            <span class="chip exp" id="export-chip"><span>Export check runs at the end</span></span>
          </div>
          <section class="card feed-card" aria-labelledby="feed-h">
            <h2 id="feed-h" class="h-sm">Live feed</h2>
            <ol class="feed" id="feed" role="log" tabindex="0" aria-label="Run events, newest last">
              <li class="feed-wait" data-k="wait"><time></time><span>Waiting for the first event…</span></li>
            </ol>
          </section>
        </div>
        <aside class="card now-card" aria-labelledby="now-h">
          <p class="eyebrow">Now</p>
          <h2 id="now-h" class="now-step">Connecting…</h2>
          <p class="now-what" id="now-what"></p>
          <dl class="counters" id="counters">${COUNTERS.map((c) => `
            <div class="ctr" data-k="${c.k}"><dt>${c.label}</dt><dd><span class="ctr-v unk">–</span><span class="ctr-of"></span></dd></div>`).join("")}</dl>
          <p class="now-note" id="now-note"></p>
        </aside>
      </div>
    </section>`;

  flow = new Flow($("#flow"), $("#nodes"));
  let failures = 0, finishedOnce = false, headerSig = "", stored = null;
  const seen = [];                      // log lines already shown, in order (the feed's keys)
  if (api.isStored(jobId)) {            // the stored run's own report, read-only (D-187)
    api.report(jobId).then((r) => { stored = r; }).catch(() => { stored = null; });
  }

  const poll = async () => {
    if (!alive) return;
    let job;
    try {
      job = await api.job(jobId);
      failures = 0;
    } catch (err) {
      if (err.status === 404 && api.isStored(jobId)) {
        failure(main, "No stored run with this ID", "Only finished run folders under runs/ can be replayed.",
          `<a class="primary" href="#/">${icon("arrow")} Back to start</a>`);
        leaveLive();
        return;
      }
      if (err.status === 404) {
        failure(main, "This run is no longer on the server",
          "The local server keeps jobs in memory, so a restart forgets them. Start the run again from the start screen.",
          `<a class="primary" href="#/">${icon("arrow")} Back to start</a>`);
        leaveLive();
        return;
      }
      failures++;
      setText($("#live-sub"), `Lost the connection to the local server; retrying (${failures})…`);
      timer = setTimeout(poll, Math.min(8000, 1000 * 2 ** Math.min(failures, 3)));
      return;
    }
    update(job);
    if (job.status === "finished" && !finishedOnce) {
      finishedOnce = true;
      await finished(job);
    }
    if (job.status === "queued" || job.status === "running") timer = setTimeout(poll, api.isStored(jobId) ? 250 : 1000);
  };

  /** Append only the log lines not shown yet. The job view returns its latest 40 lines, so
   * the new ones are those after the longest overlap between what is shown and that window.
   * Existing rows are never touched; nothing happens when nothing is new. */
  function appendFeed(log) {
    let m = Math.min(seen.length, log.length);
    while (m > 0 && !log.slice(0, m).every((l, i) => l === seen[seen.length - m + i])) m--;
    const fresh = log.slice(m);
    if (!fresh.length) return;
    seen.push(...fresh);
    const rows = fresh.filter((l) => !quiet(l));
    if (!rows.length) return;
    const feed = $("#feed");
    const atEnd = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 48;
    const frag = document.createDocumentFragment();
    rows.forEach((l) => {
      const mm = /^(\d{4}-\d\d-\d\dT(\d\d:\d\d:\d\d))\S*\s(.*)$/s.exec(l);
      const text = mm ? mm[3] : l;
      const li = document.createElement("li");
      li.className = "new";
      li.innerHTML = `<time>${esc(mm ? mm[2] : "")}</time><span>${esc(text.replace(/^finished /, "Finished "))}</span>`;
      frag.append(li);
    });
    feed.append(frag);                  // add first, then drop the placeholder: never empty
    feed.querySelector(".feed-wait")?.remove();
    if (atEnd) feed.scrollTo({ top: feed.scrollHeight, behavior: reduced() ? "auto" : "smooth" });
  }

  function setCounters(job) {
    const vals = stored ? countersFrom(stored) : null;
    COUNTERS.forEach((c) => {
      const box = $(`.ctr[data-k="${c.k}"]`);
      const item = vals?.[c.k];
      const known = !!item && (job.status === "finished" || job.steps_done.includes(c.after));
      const v = known ? item.v : "–";
      const of = !known ? "" : c.k === "quotes" ? `of ${fmtNum(item.of)} cited`
        : item.of != null ? `of ${fmtNum(item.of)}` : "";
      const vEl = box.querySelector(".ctr-v");
      if (vEl.textContent !== v) {
        vEl.textContent = v;
        vEl.classList.toggle("unk", !known);
        vEl.title = known ? "" : "Not known yet";
        if (known && !reduced()) vEl.classList.add("bump");
      }
      setText(box.querySelector(".ctr-of"), of);
    });
    setText($("#now-note"), stored
      ? "Numbers are this run's own, each shown once the step that produced it is done."
      : "Numbers come from the run's report and appear when it is ready; nothing is estimated.");
  }

  function update(job) {
    const hs = `${job.status}|${job.mode}`;
    if (hs !== headerSig) { headerSig = hs; setHeader({ jobId, job, active: null }); }
    const kind = job.mode === "stored" ? "Replay of a stored run · no engine call"
      : job.mode === "offline" ? "Offline re-run · cached answers, no network"
        : job.mode === "mock" ? "Mock run · never exported" : "Live run";
    setText($("#live-kind"), `${job.idea_id || "Typed idea"} · ${kind}`);
    setText($("#live-h"), {
      queued: "Waiting for the previous run to finish…",
      running: "Tracing the idea",
      finished: "Finished. The report is ready.",
      failed: "The run failed.",
      timed_out: "The run stopped at its time limit.",
    }[job.status] || job.status);
    const done = job.steps_done.length, all = job.steps.length;
    setText($("#live-sub"), job.mode === "stored"
      ? `${done} of ${all} steps · ${fmtElapsed(job.elapsed_s)} into the stored run · played faster than it ran`
      : `${done} of ${all} steps done · ${fmtElapsed(job.elapsed_s)} elapsed`);
    let frontier = 0;
    document.querySelectorAll("#nodes .node").forEach((li, i) => {
      const st = job.status === "finished" ? "done" : nodeState(NODES[i], job);
      const cls = `node ${st}`;
      if (li.className !== cls) li.className = cls;
      li.querySelectorAll(".n-sub i").forEach((pip) => {
        const c = job.steps_done.includes(pip.dataset.s) ? "on" : pip.dataset.s === job.step ? "now" : "";
        if (pip.className !== c) pip.className = c;
      });
      if (st !== "todo") frontier = i;
    });
    flow.setFrontier(job.status === "finished" ? NODES.length - 1 : frontier);
    const step = job.status === "running" ? (job.step_label || "Starting") : job.status === "queued" ? "Waiting"
      : job.status === "finished" ? "All steps done" : "Stopped";
    setText($("#now-h"), step);
    setText($("#now-what"), job.status === "running" ? (PLAIN[job.step] || "")
      : job.status === "queued" ? "Another run is using the engine; this one starts when it ends."
        : job.status === "finished" ? "The report and its export check are ready."
          : (job.error || "No detail was recorded."));
    appendFeed(job.log || []);
    setCounters(job);
    if ((job.status === "failed" || job.status === "timed_out") && !$("#live-fail")) {
      $("#live-actions").innerHTML = `<a class="primary big" id="live-fail" href="#/">${icon("arrow")} Back to start</a>`;
      $(".now-card").classList.add("failcard");
      flow.stop();
    }
  }

  async function finished(job) {
    let report;
    try { report = await api.report(jobId); } catch (err) {
      setText($("#now-note"), `The report could not be loaded: ${err.message}`);
      return;
    }
    stored = report;
    setCounters(job);
    const counts = countsFrom(report);
    document.querySelectorAll("#nodes .n-count").forEach((el) => {
      const c = counts[el.dataset.e];
      el.innerHTML = c ? `${esc(c.text)}${c.sub ? `<span class="n-c2">${esc(c.sub)}</span>` : ""}` : "";
    });
    flow.setDensity(NODES.map((n) => counts[n.e]));
    const btn = $("#open-results");
    btn.href = `#/results/${encodeURIComponent(jobId)}`;
    btn.removeAttribute("aria-disabled");
    const chip = $("#export-chip");
    chip.className = `chip exp ${report.export_allowed ? "ok" : "blocked"}`;
    chip.title = report.export_message || "";
    chip.innerHTML = `${report.export_allowed ? icon("check") : icon("warn")}<span>${report.export_allowed ? "Export allowed" : "Export blocked"}</span>`;
    if (!report.export_allowed) chip.insertAdjacentHTML("afterend", `<p class="export-why">${esc(report.export_message)}</p>`);
    btn.focus({ preventScroll: true });
    setHeader({ jobId, job, active: null });
  }

  poll();
}

/** Dots flowing left to right up to the stage now running; at each stage a dot survives with
 * the ratio of the stage counts (log scale), so the stream thins only where the run's own
 * numbers fall. Before the counts are known every dot survives. */
class Flow {
  constructor(canvas, nodes) {
    this.c = canvas; this.ctx = canvas.getContext("2d"); this.nodes = nodes;
    this.dots = []; this.frontier = 0; this.keep = null; this.spawn = 0; this.raf = 0; this.on = true;
    this.ro = new ResizeObserver(() => this.size());
    this.ro.observe(canvas.parentElement);
    this.size();
    if (reduced()) { this.drawStatic(); return; }
    this.loop = () => {
      if (!this.on) return;
      if (!document.hidden) { this.tick(); this.draw(); }
      this.raf = requestAnimationFrame(this.loop);
    };
    this.raf = requestAnimationFrame(this.loop);
  }

  size() {
    const r = this.c.parentElement.getBoundingClientRect();
    const dpr = Math.min(devicePixelRatio || 1, 2);
    this.w = r.width; this.h = r.height;
    this.c.width = Math.round(this.w * dpr); this.c.height = Math.round(this.h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const base = this.c.parentElement.getBoundingClientRect().left;
    this.xs = [...this.nodes.children].map((li) => {
      const p = li.querySelector(".pip").getBoundingClientRect();
      return { x: p.left + p.width / 2 - base, y: p.top + p.height / 2 - r.top };
    });
    if (reduced()) this.drawStatic();
  }

  setFrontier(i) { this.frontier = i; if (reduced()) this.drawStatic(); }

  setDensity(counts) {
    // weight per node: log10(1 + count); stages without their own count pass dots through
    const w = [];
    counts.forEach((c, i) => {
      const prev = i ? w[i - 1] : null;
      w.push(c && c.n != null && !c.pass ? Math.log10(1 + c.n) : prev ?? 3);
    });
    w[0] = w[1] ?? w[0];
    this.keep = w.map((v, i) => (i === 0 ? 1 : Math.min(1, v / Math.max(1e-6, w[i - 1]))));
    this.weights = w;
    if (reduced()) this.drawStatic();
  }

  tick() {
    const xs = this.xs;
    if (!xs?.length) return;
    this.spawn += 0.55;
    while (this.spawn >= 1) {
      this.spawn -= 1;
      this.dots.push({ x: xs[0].x, y: xs[0].y + (Math.random() - 0.5) * 10, v: 1.1 + Math.random() * 0.9, seg: 0, a: 1 });
    }
    const end = xs[this.frontier].x;
    for (const d of this.dots) {
      d.x += d.v;
      const next = xs[d.seg + 1];
      if (next && d.x >= next.x) {
        d.seg++;
        if (this.keep && Math.random() > this.keep[d.seg]) d.dead = true;
      }
      if (d.x >= end) { d.a -= 0.08; d.x = Math.min(d.x, end + 6); }
      if (d.a <= 0) d.dead = true;
      d.y += (xs[0].y - d.y) * 0.002;
    }
    this.dots = this.dots.filter((d) => !d.dead);
  }

  draw() {
    const g = this.ctx;
    g.clearRect(0, 0, this.w, this.h);
    if (!this.xs?.length) return;
    const y = this.xs[0].y;
    g.strokeStyle = "rgba(60,52,40,.14)"; g.lineWidth = 2;
    g.beginPath(); g.moveTo(this.xs[0].x, y); g.lineTo(this.xs.at(-1).x, y); g.stroke();
    g.strokeStyle = "rgba(79,70,229,.45)";
    g.beginPath(); g.moveTo(this.xs[0].x, y); g.lineTo(this.xs[this.frontier].x, y); g.stroke();
    g.fillStyle = "rgba(79,70,229,.9)";
    for (const d of this.dots) {
      g.globalAlpha = Math.max(0, d.a);
      g.beginPath(); g.arc(d.x, d.y, 2, 0, 6.2832); g.fill();
    }
    g.globalAlpha = 1;
  }

  drawStatic() {        // reduced motion: evenly spaced dots, thinned by the same ratios
    const g = this.ctx;
    if (!this.xs?.length) return;
    this.dots = [];
    let density = 1;
    for (let s = 0; s < this.frontier; s++) {
      if (this.keep) density *= this.keep[s] ?? 1;
      const a = this.xs[s].x, b = this.xs[s + 1].x, n = Math.max(1, Math.round(((b - a) / 9) * density));
      for (let k = 1; k <= n; k++) this.dots.push({ x: a + ((b - a) * k) / (n + 1), y: this.xs[0].y, a: 1 });
    }
    this.draw();
  }

  stop() { this.on = false; cancelAnimationFrame(this.raf); this.ro.disconnect(); }
}
