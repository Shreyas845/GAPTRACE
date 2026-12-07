// GapTrace local UI: hash routes over the local API. Plain ES modules, no build step, and
// nothing is fetched from outside 127.0.0.1.
//   #/                      Start
//   #/run/JOB               Live run (reconnects on reload)
//   #/stored/RUN            Replay of a stored run (no engine call); then JOB = stored:RUN
//   #/results/JOB[/GAP]     Results
//   #/report/JOB            Report and export
//   #/evidence/JOB[/TAB]    Full evidence
import * as api from "./api.js";
import { renderEvidence } from "./evidence.js";
import { leaveLive, renderLive } from "./live.js";
import { renderReport } from "./report.js";
import { renderResults } from "./results.js";
import { leaveStart, renderStart } from "./start.js";
import { $, closeDrawer, failure, reduced, setHeader } from "./ui.js";
import { icon } from "./vocab.js";

const main = $("#main");
let first = true;

function skeleton() {
  main.innerHTML = `<div class="wrap results" aria-busy="true">
    <div class="card"><div class="sk sk-lines"><i></i><i style="width:70%"></i></div></div>
    <div class="card"><div class="sk sk-block"></div></div>
    <div class="card"><div class="sk sk-block tall"></div></div></div>`;
}

async function withReport(jobId, render) {
  skeleton();
  let job;
  try {
    job = await api.job(jobId);
  } catch (err) {
    setHeader();
    if (err.status === 404 && api.isStored(jobId)) {
      failure(main, "No stored run with this ID", "Only finished run folders under runs/ can be replayed.",
        `<a class="primary" href="#/">${icon("arrow")} Back to start</a>`);
    } else if (err.status === 404) {
      failure(main, "This run is no longer on the server",
        "The local server keeps jobs in memory, so a restart forgets them. Start the run again.",
        `<a class="primary" href="#/">${icon("arrow")} Back to start</a>`);
    } else {
      failure(main, "The local server did not answer", `${err.message}. Check that "gaptrace serve" is running.`,
        `<button class="primary" onclick="location.reload()">Try again</button>`);
    }
    return;
  }
  if (job.status !== "finished") { location.replace(`#/run/${jobId}`); return; }
  try {
    const report = await api.report(jobId);
    render(report, job);
  } catch (err) {
    failure(main, "The report could not be loaded", err.message,
      `<button class="primary" onclick="location.reload()">Try again</button>`);
  }
}

async function route() {
  const [, name = "", id = "", extra = ""] = location.hash.replace(/^#/, "").split("/").map(decodeURIComponent);
  closeDrawer();
  leaveStart();
  leaveLive();
  document.body.classList.toggle("has-dots", ["results", "report", "evidence"].includes(name));
  if (!first) { scrollTo({ top: 0 }); main.focus({ preventScroll: true }); }
  first = false;
  if (!name || !id) { await renderStart(main); return; }
  if (name === "stored") {
    api.startPlayback(`stored:${id}`);
    location.replace(`#/run/${encodeURIComponent(`stored:${id}`)}`);
    return;
  }
  if (name === "run") { renderLive(main, id); return; }
  const pages = {
    results: (r, j) => { setHeader({ jobId: id, job: j, active: "results" }); renderResults(main, r, j, { gap: extra || null }); },
    report: (r, j) => { setHeader({ jobId: id, job: j, active: "report" }); renderReport(main, r, j); },
    evidence: (r, j) => { setHeader({ jobId: id, job: j, active: "evidence" }); renderEvidence(main, r, j, extra || undefined); },
  };
  if (!pages[name]) { location.replace("#/"); return; }
  await withReport(id, pages[name]);
}

/* Quiet dot grid behind the result pages: a CSS-mask spotlight follows the cursor and the
   grid drifts slightly with scroll. Cards are opaque, so dots never sit behind body text. */
function background() {
  const root = document.documentElement;
  if (reduced()) return;
  let raf = 0, mx = -999, my = -999;
  const paint = () => {
    raf = 0;
    root.style.setProperty("--mx", `${mx}px`);
    root.style.setProperty("--my", `${my}px`);
    root.style.setProperty("--py", `${(-scrollY * 0.12).toFixed(1)}px`);
  };
  const ask = () => { raf ||= requestAnimationFrame(paint); };
  addEventListener("pointermove", (e) => { mx = e.clientX; my = e.clientY; ask(); }, { passive: true });
  document.addEventListener("pointerleave", () => { mx = my = -999; ask(); });
  addEventListener("scroll", ask, { passive: true });
}

addEventListener("hashchange", route);
background();
route();
