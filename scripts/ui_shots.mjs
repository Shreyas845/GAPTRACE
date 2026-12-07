// UI screenshots and a network check, with no npm packages (Phase 5U).
// Drives the Chromium that Playwright installed, over the DevTools protocol, using Node's
// built-in WebSocket (Node 22 or later). It saves a PNG per shot at deviceScaleFactor 2 and
// lists every request the pages made. It exits 1 if any request leaves localhost.
//
//   node scripts/ui_shots.mjs http://127.0.0.1:8790/results.html docs/ui_screens
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync, mkdtempSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [, , base = "http://127.0.0.1:8790/results.html", outDir = "docs/ui_screens", gap = "G-22fb1e3a18c0f952"] = process.argv;
const local = process.env.LOCALAPPDATA || "";
const candidates = [
  join(local, "ms-playwright", "chromium_headless_shell-1228", "chrome-headless-shell-win64", "chrome-headless-shell.exe"),
  join(local, "ms-playwright", "chromium-1228", "chrome-win64", "chrome.exe"),
];
const chrome = process.env.GAPTRACE_CHROME || candidates.find(existsSync);
if (!chrome) { console.error("No Chromium found; set GAPTRACE_CHROME."); process.exit(2); }

const SHOTS = [
  { name: "results-1920x1080-light", w: 1920, h: 1080 },
  { name: "results-1366x768-light", w: 1366, h: 768 },
  { name: "results-1920x1080-dark", w: 1920, h: 1080, dark: true },
  { name: "results-1366x768-dark", w: 1366, h: 768, dark: true },
  { name: "results-1920x1080-timeline", w: 1920, h: 1080, scrollTo: "#timeline" },
  { name: "results-1366x768-timeline", w: 1366, h: 768, scrollTo: "#timeline" },
  { name: "results-1920x1080-drawer", w: 1920, h: 1080, scrollTo: "#timeline", drawer: true },
  { name: "results-1366x768-drawer-dark", w: 1366, h: 768, dark: true, scrollTo: "#timeline", drawer: true },
  { name: "results-1366-fullpage", w: 1366, h: 768, full: true },
];

const port = 9333;
const proc = spawn(chrome, ["--headless", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
  `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(join(tmpdir(), "gt-ui-"))}`, "about:blank"],
  { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function browserWs() {
  for (let i = 0; i < 50; i++) {
    try { return (await (await fetch(`http://127.0.0.1:${port}/json/version`)).json()).webSocketDebuggerUrl; }
    catch { await sleep(200); }
  }
  throw new Error("Chromium did not start");
}

const ws = new WebSocket(await browserWs());
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let nextId = 1;
const pending = new Map();
const listeners = [];
ws.addEventListener("message", (m) => {
  const msg = JSON.parse(m.data);
  if (msg.id && pending.has(msg.id)) {
    const { res, rej } = pending.get(msg.id); pending.delete(msg.id);
    msg.error ? rej(new Error(msg.error.message)) : res(msg.result);
  } else listeners.forEach((fn) => fn(msg));
});
const send = (method, params = {}, sessionId) => new Promise((res, rej) => {
  const id = nextId++; pending.set(id, { res, rej });
  ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
});

const requests = [];
listeners.push((msg) => { if (msg.method === "Network.requestWillBeSent") requests.push(msg.params.request.url); });

mkdirSync(outDir, { recursive: true });
for (const s of SHOTS) {
  const { targetId } = await send("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
  const call = (m, p) => send(m, p, sessionId);
  await call("Network.enable");
  await call("Page.enable");
  await call("Emulation.setDeviceMetricsOverride", { width: s.w, height: s.h, deviceScaleFactor: 2, mobile: false });
  await call("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: s.dark ? "dark" : "light" }] });
  await call("Page.navigate", { url: base });
  const evalJs = async (expr) => (await call("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result.value;
  for (let i = 0; i < 100 && !(await evalJs("!!document.querySelector('.lane') && document.querySelector('#main').getAttribute('aria-busy') === 'false'")); i++) await sleep(100);
  if (s.scrollTo) await evalJs(`document.querySelector('${s.scrollTo}').scrollIntoView({block:'start'}); window.scrollBy(0, -76); true`);
  await sleep(1600);                                   // timeline lanes finish drawing
  if (s.drawer) { await evalJs(`document.querySelector('.lane[data-gap="${gap}"]').click(); true`); await sleep(700); }
  let clip;
  if (s.full) {
    const hgt = await evalJs("document.documentElement.scrollHeight");
    clip = { x: 0, y: 0, width: s.w, height: hgt, scale: 1 };
  }
  const { data } = await call("Page.captureScreenshot", { format: "png", captureBeyondViewport: !!s.full, ...(clip ? { clip } : {}) });
  writeFileSync(join(outDir, `${s.name}.png`), Buffer.from(data, "base64"));
  console.log(`saved ${s.name}.png (${s.w}x${s.h} @2x${s.dark ? ", dark" : ""}${s.drawer ? ", drawer open" : ""})`);
  await send("Target.closeTarget", { targetId });
}

const external = [...new Set(requests)].filter((u) => !/^(https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:\d+)?\/|data:|about:)/.test(u));
console.log(`requests: ${requests.length}, unique ${new Set(requests).size}; leaving localhost: ${external.length}`);
external.forEach((u) => console.log("  EXTERNAL", u));
ws.close(); proc.kill();
process.exit(external.length ? 1 : 0);
