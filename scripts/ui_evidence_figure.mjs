// Single-column paper figure of the Evidence drawer (ui_evidence.png), with no npm packages.
// Against a running `gaptrace serve` (with the record store up), it opens the stored run's
// Results, opens one gap's drawer, expands one closure condition (its verified quote) and saves
// the drawer at a fixed CSS width and deviceScaleFactor 3. To fit one column, the capture alone
// hides the closing-paper, source-passage, how-we-searched and summary sections, the condition's
// one-line rule sentence (it repeats the chips and reasons) and the "Show the whole passage" link.
//
// Add `480 compact` to show only the opened condition, without its reason list (about 5.5 in tall
// at 3.5 in wide instead of 7.7 in).
//
//   node scripts/ui_evidence_figure.mjs http://127.0.0.1:8765 docs/figures/ui_evidence.png R-01M98PFV6GBKY4JGH4Z4XXNAJ9 G-22fb1e3a18c0f952 65B 480 compact
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

const [, , base = "http://127.0.0.1:8765", out = "docs/figures/ui_evidence.png", runId = "R-01M98PFV6GBKY4JGH4Z4XXNAJ9",
  gap = "G-22fb1e3a18c0f952", condText = "65B", widthArg = "480", mode = "full"] = process.argv;
const compact = mode === "compact";
const W = Number(widthArg);
const local = process.env.LOCALAPPDATA || "";
const chrome = process.env.GAPTRACE_CHROME || [
  join(local, "ms-playwright", "chromium_headless_shell-1228", "chrome-headless-shell-win64", "chrome-headless-shell.exe"),
  join(local, "ms-playwright", "chromium-1228", "chrome-win64", "chrome.exe"),
].find(existsSync);
if (!chrome) { console.error("No Chromium found; set GAPTRACE_CHROME."); process.exit(2); }
const port = 9335;
const proc = spawn(chrome, ["--headless", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
  `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(join(tmpdir(), "gt-fig-"))}`, "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let wsUrl;
for (let i = 0; i < 50 && !wsUrl; i++) {
  try { wsUrl = (await (await fetch(`http://127.0.0.1:${port}/json/version`)).json()).webSocketDebuggerUrl; } catch { await sleep(200); }
}
const ws = new WebSocket(wsUrl);
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let nextId = 1;
const pending = new Map();
ws.addEventListener("message", (m) => {
  const msg = JSON.parse(m.data);
  if (msg.id && pending.has(msg.id)) {
    const { res, rej } = pending.get(msg.id); pending.delete(msg.id);
    msg.error ? rej(new Error(msg.error.message)) : res(msg.result);
  }
});
const send = (method, params = {}, sessionId) => new Promise((res, rej) => {
  const id = nextId++; pending.set(id, { res, rej });
  ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
});
const { targetId } = await send("Target.createTarget", { url: "about:blank" });
const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
const call = (m, p) => send(m, p, sessionId);
const js = async (expr) => {
  const r = await call("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
};
await call("Page.enable"); await call("Runtime.enable");
await call("Emulation.setDeviceMetricsOverride", { width: 1366, height: 900, deviceScaleFactor: 3, mobile: false });
await call("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: "reduce" }, { name: "prefers-color-scheme", value: "light" }] });
await call("Page.navigate", { url: `${base}/#/results/stored:${runId}` });
for (let i = 0; i < 100 && !(await js(`!!document.querySelector('.row[data-gap="${gap}"]')`)); i++) await sleep(200);
const info = await js(`(async () => {
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  document.querySelector('.row[data-gap="${gap}"]').click();
  await wait(900);
  const d = document.querySelector('#drawer');
  const secs = [...d.querySelectorAll('.dr-sec')];
  const head = (s) => (s.querySelector('h3, .eyebrow, summary')?.textContent || s.textContent).trim().toLowerCase();
  const conds = secs.find((s) => head(s).startsWith('closure conditions'));
  if (!conds) throw new Error('no closure-conditions section');
  const items = [...conds.querySelectorAll('details, li, .cond')].filter((e) => e.textContent.includes(${JSON.stringify(condText)}));
  const toggle = items.map((e) => e.querySelector('summary, button')).find(Boolean);
  if (!toggle) throw new Error('no toggle for the condition');
  toggle.click();
  await wait(700);
  // capture only: keep the header and the closure conditions; drop what repeats or is on-screen only
  secs.forEach((s) => { const h = head(s);
    if (h.startsWith('closing paper') || h.startsWith('the gap, as its source') || h.startsWith('how we searched')
      || h.startsWith('summary')) s.style.display = 'none'; });
  const open = toggle.closest('details') || conds;
  open.querySelectorAll('p.body-s, .psg-more').forEach((e) => { e.style.display = 'none'; });
  if (${compact}) {   // compact: only the opened condition, without its reason list
    open.querySelectorAll('ul.reasons').forEach((e) => { e.style.display = 'none'; });
    [...conds.querySelectorAll('details')].filter((e) => e !== open).forEach((e) => { e.style.display = 'none'; });
  }
  const st = document.createElement('style');
  st.textContent = '#drawer { width: ${W}px !important; max-width: none !important; } #drawer .close { display: none !important; } #drawer { box-shadow: none !important; border: 0 !important; }'
    + ' #drawer, #drawer * { animation: none !important; transition: none !important; }';
  document.head.append(st);
  await wait(400);
  const inner = d.querySelector('.drawer-in') || d;
  inner.style.height = 'auto'; inner.style.maxHeight = 'none'; inner.style.overflow = 'visible';
  d.style.height = 'auto'; d.style.maxHeight = 'none'; d.style.overflow = 'visible'; d.style.bottom = 'auto';
  await wait(200);
  const r = d.getBoundingClientRect();
  return { x: r.left, y: r.top, width: r.width, height: Math.max(r.height, inner.scrollHeight),
    hidden: secs.filter((s) => s.style.display === 'none').map(head), expanded: toggle.textContent.trim().replace(/\\s+/g, ' ').slice(0, 90) };
})()`);
await call("Emulation.setDeviceMetricsOverride", { width: 1366, height: Math.ceil(info.y + info.height + 4), deviceScaleFactor: 3, mobile: false });
await sleep(300);
// clip to the drawer, ending 24 px below its last shown section (no trailing padding)
const box = await js(`(() => { const r = document.querySelector('#drawer').getBoundingClientRect();
  const last = [...document.querySelectorAll('#drawer .dr-sec')].filter((s) => s.style.display !== 'none').pop();
  return { x: r.left, y: r.top, width: r.width, height: Math.min(r.height, last.getBoundingClientRect().bottom + 24 - r.top) }; })()`);
const { data } = await call("Page.captureScreenshot", { format: "png", clip: { ...box, scale: 1 } });
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, Buffer.from(data, "base64"));
console.log(`saved ${out}: ${Math.round(box.width)}x${Math.round(box.height)} CSS px at 3x (${Math.round(box.width * 3)}x${Math.round(box.height * 3)} px)`);
console.log(`expanded: ${info.expanded}`);
console.log(`hidden in the capture: ${info.hidden.join("; ")}`);
ws.close();
proc.kill();
