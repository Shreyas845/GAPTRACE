// Same-origin calls to the local API only (127.0.0.1). Nothing else is fetched.

export async function getJson(url, opts = {}) {
  const r = await fetch(url, { cache: "no-store", ...opts });
  let body = null;
  try { body = await r.json(); } catch { /* not JSON */ }
  if (!r.ok) {
    const err = new Error((body && (body.detail?.[0]?.msg || body.detail)) || `HTTP ${r.status}`);
    err.status = r.status;
    throw err;
  }
  return body;
}

let configCache = null;
export async function config() {
  configCache ??= getJson("/api/config");
  return configCache;
}

/* ---------- stored-run player (D-187) ----------
   An ID "stored:R-…" names a finished run folder. Its view and report are read-only files
   the run wrote; no engine runs. The player replays the run's logged stage order at a
   watchable pace (about PLAY_S seconds); it is display only and shows no estimated number. */
const STORED = "stored:";
const PLAY_S = 16;
export const isStored = (id) => id.startsWith(STORED);
const storedBase = (id) => `/api/stored-runs/${encodeURIComponent(id.slice(STORED.length))}`;
const storedViews = new Map();
export const storedRuns = () => getJson("/api/stored-runs");

export function startPlayback(id) {
  try { sessionStorage.setItem(`play:${id}`, String(Date.now())); } catch { /* private mode */ }
}

function storedView(id) {
  if (!storedViews.has(id)) {
    const p = getJson(storedBase(id));
    storedViews.set(id, p);
    p.catch(() => storedViews.delete(id));
  }
  return storedViews.get(id);
}

/** Each stage's place in the playback: logged stages take a share of PLAY_S that follows
 * their logged duration; a stage with no logged event takes a short fixed slot. */
function schedule(v) {
  const total = Math.max(1, v.duration_s || 1);
  let realEnd = 0, at = 0;
  return v.timeline.map((s) => {
    const end = s.end_s != null ? Math.max(realEnd, s.end_s) : null;
    const share = end != null ? Math.max(0.8, ((end - realEnd) / total) * PLAY_S) : 0.6;
    if (end != null) realEnd = end;
    at += share;
    return { ...s, at, real_end: end };
  });
}

function playedJob(id, v) {
  let started = null;
  try { started = Number(sessionStorage.getItem(`play:${id}`)) || null; } catch { /* none */ }
  const plan = schedule(v);
  const t = started ? (Date.now() - started) / 1000 : Infinity;
  const done = plan.filter((s) => s.at <= t);
  const next = plan.find((s) => s.at > t);
  const t0 = v.started_at ? Date.parse(v.started_at) : null;
  // A stage with no logged event shows as done in the strip and adds no feed row.
  const log = done.filter((s) => s.real_end != null && t0 != null)
    .map((s) => `${new Date(t0 + s.real_end * 1000).toISOString().replace(/\.\d+Z$/, "Z")} finished ${s.label}`);
  const lastReal = [...done].reverse().find((s) => s.real_end != null);
  return {
    job_id: id, run_id: v.run_id, mode: "stored", status: next ? "running" : "finished",
    step: next ? next.step : null, step_label: next ? next.label : null,
    steps: v.steps, steps_done: done.map((s) => s.step), log,
    elapsed_s: next ? (lastReal ? lastReal.real_end : 0) : v.duration_s,
    idea_id: v.idea_id, as_of: v.as_of, snapshot: v.snapshot, profile: v.profile,
    export_allowed: v.export_allowed, export_message: v.export_message, llm_calls: v.llm_calls,
    is_mock: v.is_mock,
  };
}

export async function job(id) {
  if (isStored(id)) return playedJob(id, await storedView(id));
  return getJson(`/api/runs/${encodeURIComponent(id)}`);
}

const reports = new Map();
export async function report(id) {
  if (!reports.has(id)) {
    const p = getJson(isStored(id) ? `${storedBase(id)}/report` : `/api/runs/${encodeURIComponent(id)}/report`);
    reports.set(id, p);
    p.catch(() => reports.delete(id));
  }
  return reports.get(id);
}

export const submit = (body) => getJson("/api/runs", {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

export const exportUrl = (id, fmt) => (isStored(id) ? `${storedBase(id)}/export/${fmt}`
  : `/api/runs/${encodeURIComponent(id)}/export/${fmt}`);
