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

export const job = (id) => getJson(`/api/runs/${encodeURIComponent(id)}`);

const reports = new Map();
export async function report(id) {
  if (!reports.has(id)) {
    const p = getJson(`/api/runs/${encodeURIComponent(id)}/report`);
    reports.set(id, p);
    p.catch(() => reports.delete(id));
  }
  return reports.get(id);
}

export const submit = (body) => getJson("/api/runs", {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

export const exportUrl = (id, fmt) => `/api/runs/${encodeURIComponent(id)}/export/${fmt}`;
