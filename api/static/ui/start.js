// Start screen: one idea box, the demo ideas (replay a stored run, or re-run offline from the
// cache), and what the tool does and does not claim.
import * as api from "./api.js";
import { PaperMobile } from "./mobile.js";
import { ParticleField } from "./particles.js";
import { $, setHeader, toast } from "./ui.js";
import { esc, icon } from "./vocab.js";

// The prebuilt demo ideas (`gaptrace prebuild`). "Replay" plays the newest stored real run of
// the idea from its run folder (no engine call). "Re-run offline" runs the engine again from
// the LLM cache and stored pools, with no network. Each idea uses its demo cache's snapshot.
const DEMOS = [
  { id: "TH-I06", snapshot: "S-b52ec2bcfe23c873" },
  { id: "TH-I04", snapshot: "S-b52ec2bcfe23c873" },
  { id: "TH-I01", snapshot: "S-cf65e55767dd7a97" },
];

let field = null, mobile = null;

export function leaveStart() {
  field?.destroy();
  field = null;
  mobile?.destroy();
  mobile = null;
  document.body.classList.remove("on-start");
}

function firstWords(text) {
  const words = text.replace(/\s+/g, " ").trim().split(" ");
  let out = "";
  for (const w of words) { if ((out + " " + w).trim().length > 18) break; out = (out + " " + w).trim(); }
  return out || words[0].slice(0, 18);
}

export async function renderStart(main) {
  document.body.classList.add("on-start");
  setHeader();
  main.innerHTML = `
    <section class="start wrap">
      <h1 class="sr-only">GapTrace</h1>
      <div class="hero-word" id="hero-word" aria-hidden="true"></div>
      <p class="tagline">Find where papers state a research gap, and check with verified quotes whether later work meets its frozen closure conditions.</p>
      <form class="ask" id="ask" novalidate>
        <label class="sr-only" for="idea">Your research idea</label>
        <textarea id="idea" rows="3" maxlength="5000" placeholder="Describe a research idea in a few sentences…" required></textarea>
        <div class="ask-row">
          <details class="opts">
            <summary>Options</summary>
            <div class="opts-grid">
              <label>As of <input type="date" id="as-of" required></label>
              <label>Snapshot <input type="text" id="snapshot" spellcheck="false" autocomplete="off"></label>
              <label>Domain <select id="domain"><option value="auto">Auto (E1 label, then similarity)</option></select></label>
              <fieldset><legend>Typed ideas run</legend>
                <label><input type="radio" name="mode" value="real" checked> Live (private calls: Groq or a local model)</label>
                <label><input type="radio" name="mode" value="mock"> Mock (fixture corpus, never exported)</label>
              </fieldset>
            </div>
          </details>
          <button class="primary" type="submit" id="go">Trace this idea ${icon("arrow")}</button>
        </div>
        <p class="form-err" id="form-err" role="alert" hidden></p>
      </form>
      <div class="examples" id="stored" aria-label="Replay a stored run">
        <span class="ex-l">Or replay a stored run</span>
      </div>
      <div class="examples" id="examples" aria-label="Re-run a demo offline">
        <span class="ex-l">or re-run a demo offline</span>
      </div>
      <p class="claims"><b>Shows</b> gap verdicts and anticipation labels from versioned rules, each tied to a verified quote.
        <b>Does not claim</b> that an idea is new, and gives no score. UNDETERMINED is a result, not an error.</p>
    </section>`;

  field?.destroy();
  field = new ParticleField($("#field"), () => $("#hero-word").getBoundingClientRect());
  field.form("GapTrace", { drift: 700 });
  mobile?.destroy();
  // Keep clear of the drawn title (its dots, plus room for the cursor's push) and the content.
  mobile = new PaperMobile(() => {
    const w = field?.box, pad = 48;
    if (w) $("#hero-word").dataset.drawn = [w.left, w.top, w.right, w.bottom].map(Math.round).join(",");  // read by the UI checks
    const title = w ? { left: w.left - pad, right: w.right + pad, top: w.top - pad, bottom: w.bottom + pad, width: w.width + 2 * pad }
      : $("#hero-word").getBoundingClientRect();
    return [title, ...[".tagline", "#ask", "#stored", "#examples", ".claims"]
      .map((s) => $(s)?.getBoundingClientRect()).filter(Boolean)];
  });

  let cfg = {};
  try { cfg = await api.config(); } catch { /* the form still works with typed values */ }
  $("#as-of").value = cfg.as_of || "2026-12-01";
  $("#snapshot").value = cfg.snapshot || "";
  $("#domain").insertAdjacentHTML("beforeend", (cfg.domains || []).map((d) =>
    `<option value="${esc(d.name)}">${esc(d.id)} ${esc(d.label)}${d.measured ? "" : " (unmeasured)"}</option>`).join("")
    + `<option value="topic">Topic snapshot for this idea</option>`);
  const known = new Set(cfg.idea_ids || []);
  const demos = DEMOS.filter((d) => !cfg.idea_ids || known.has(d.id));
  $("#examples").insertAdjacentHTML("beforeend", demos.map((d) => `
    <button class="ex" data-id="${esc(d.id)}" data-snapshot="${esc(d.snapshot)}">
      ${icon("arrow")}<span>Re-run <b>${esc(d.id)}</b></span></button>`).join("")
    || `<span class="subtle">No demo idea is available on this server.</span>`);
  let runs = [];
  try { runs = await api.storedRuns(); } catch { /* the chips below say so */ }
  // Newest real run per demo idea; one whose gaps all have a verdict comes first.
  const pick = (id) => {
    const mine = runs.filter((r) => r.idea_id === id && !r.is_mock);
    return mine.find((r) => !r.incomplete_gaps) || mine[0];
  };
  const stored = DEMOS.map((d) => pick(d.id)).filter(Boolean);
  $("#stored").insertAdjacentHTML("beforeend", stored.map((r) => `
    <a class="ex" href="#/stored/${esc(r.run_id)}" title="Run ${esc(r.run_id)}, as of ${esc(r.as_of)}">
      ${icon("replay")}<span>Replay <b>${esc(r.idea_id)}</b></span></a>`).join("")
    || `<span class="subtle">No stored run of a demo idea is on this machine.</span>`);

  mobile?.layout();

  const busy = (on) => { document.querySelectorAll("#ask button, #examples button").forEach((b) => { b.disabled = on; }); };

  async function launch(body, word) {
    $("#form-err").hidden = true;
    busy(true);
    try {
      const [job] = await Promise.all([api.submit(body), field ? field.morph(word) : null]);
      location.hash = `#/run/${job.job_id}`;
    } catch (err) {
      busy(false);
      field?.form("GapTrace");
      const box = $("#form-err");
      box.textContent = `The run could not start: ${err.message}`;
      box.hidden = false;
    }
  }

  $("#examples").addEventListener("click", (e) => {
    const b = e.target.closest(".ex");
    if (!b) return;
    launch({ idea_id: b.dataset.id, as_of: $("#as-of").value, snapshot: b.dataset.snapshot, mode: "offline" },
      `Replay ${b.dataset.id}`);
  });

  $("#ask").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = $("#idea").value.trim();
    if (text.length < 20) {
      const box = $("#form-err");
      box.textContent = "Describe the idea in at least a sentence (20 characters or more).";
      box.hidden = false;
      $("#idea").focus();
      return;
    }
    const mode = document.querySelector("input[name=mode]:checked").value;
    const snapshot = $("#snapshot").value.trim() || null;
    if (mode === "real" && !snapshot) { toast("A live run needs a snapshot (Options)."); return; }
    launch({ idea_text: text, as_of: $("#as-of").value, snapshot: mode === "mock" ? null : snapshot, mode,
      domain: $("#domain").value || "auto" },
      firstWords(text));
  });
}
