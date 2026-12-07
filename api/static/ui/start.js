// Start screen: one idea box, three demo replays, and what the tool does and does not claim.
import * as api from "./api.js";
import { ParticleField } from "./particles.js";
import { $, setHeader, toast } from "./ui.js";
import { esc, icon } from "./vocab.js";

// The prebuilt demo runs (`gaptrace prebuild`): replayed from the LLM cache and stored pools,
// with no network. Each idea uses the snapshot its demo cache was built on.
const DEMOS = [
  { id: "TH-I06", snapshot: "S-b52ec2bcfe23c873" },
  { id: "TH-I04", snapshot: "S-b52ec2bcfe23c873" },
  { id: "TH-I01", snapshot: "S-cf65e55767dd7a97" },
];

let field = null;

export function leaveStart() {
  field?.destroy();
  field = null;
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
      <div class="examples" id="examples" aria-label="Demo replays">
        <span class="ex-l">Or replay a stored demo run</span>
      </div>
      <p class="claims"><b>Shows</b> gap verdicts and anticipation labels from versioned rules, each tied to a verified quote.
        <b>Does not claim</b> that an idea is new, and gives no score. UNDETERMINED is a result, not an error.</p>
    </section>`;

  field?.destroy();
  field = new ParticleField($("#field"), () => $("#hero-word").getBoundingClientRect());
  field.form("GapTrace", { drift: 700 });

  let cfg = {};
  try { cfg = await api.config(); } catch { /* the form still works with typed values */ }
  $("#as-of").value = cfg.as_of || "2026-12-01";
  $("#snapshot").value = cfg.snapshot || "";
  const known = new Set(cfg.idea_ids || []);
  const demos = DEMOS.filter((d) => !cfg.idea_ids || known.has(d.id));
  $("#examples").insertAdjacentHTML("beforeend", demos.map((d) => `
    <button class="ex" data-id="${esc(d.id)}" data-snapshot="${esc(d.snapshot)}">
      ${icon("replay")}<span>Replay <b>${esc(d.id)}</b></span></button>`).join("")
    || `<span class="subtle">No demo idea is available on this server.</span>`);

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
    launch({ idea_text: text, as_of: $("#as-of").value, snapshot: mode === "mock" ? null : snapshot, mode },
      firstWords(text));
  });
}
