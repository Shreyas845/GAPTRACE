// UI screenshots, checks and a network audit, with no npm packages (Phase 5U).
// Drives the Chromium that Playwright installed, over the DevTools protocol, using Node's
// built-in WebSocket (Node 22 or later). Against a running `gaptrace serve`, it:
//   - shoots Start (and a frame strip of its particle animation, plus the reduced-motion
//     fallback), starts a demo replay and shoots Live mid-run, reloads it to check that it
//     reconnects, then shoots Results, an open drawer, Full evidence and Report;
//   - checks horizontal overflow and a keyboard path on Results;
//   - lists every request and exits 1 if any leaves localhost.
// PNGs are saved at deviceScaleFactor 2.
//
//   node scripts/ui_shots.mjs http://127.0.0.1:8765 docs/ui_screens TH-I06 G-22fb1e3a18c0f952
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [, , base = "http://127.0.0.1:8765", outDir = "docs/ui_screens", idea = "TH-I06", gap = "G-22fb1e3a18c0f952"] = process.argv;
const SNAPSHOTS = { "TH-I06": "S-b52ec2bcfe23c873", "TH-I04": "S-b52ec2bcfe23c873", "TH-I01": "S-cf65e55767dd7a97" };
const local = process.env.LOCALAPPDATA || "";
const chrome = process.env.GAPTRACE_CHROME || [
  join(local, "ms-playwright", "chromium_headless_shell-1228", "chrome-headless-shell-win64", "chrome-headless-shell.exe"),
  join(local, "ms-playwright", "chromium-1228", "chrome-win64", "chrome.exe"),
].find(existsSync);
if (!chrome) { console.error("No Chromium found; set GAPTRACE_CHROME."); process.exit(2); }

const port = 9333;
const proc = spawn(chrome, ["--headless", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
  `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(join(tmpdir(), "gt-ui-"))}`, "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function browserWs() {
  for (let i = 0; i < 50; i++) {
    try { return (await (await fetch(`http://127.0.0.1:${port}/json/version`)).json()).webSocketDebuggerUrl; } catch { await sleep(200); }
  }
  throw new Error("Chromium did not start");
}
const ws = new WebSocket(await browserWs());
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let nextId = 1;
const pending = new Map(), listeners = [];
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

async function page(w, h, { reduce = false } = {}) {
  const { targetId } = await send("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
  const call = (m, p) => send(m, p, sessionId);
  await call("Network.enable"); await call("Page.enable"); await call("Runtime.enable");
  await call("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 2, mobile: false });
  await call("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: reduce ? "reduce" : "no-preference" }] });
  const js = async (expr) => (await call("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result.value;
  const until = async (expr, ms = 20000) => { for (let t = 0; t < ms; t += 100) { if (await js(expr)) return true; await sleep(100); } return false; };
  const shot = async (name, full = false) => {
    let clip;
    if (full) clip = { x: 0, y: 0, width: w, height: await js("document.documentElement.scrollHeight"), scale: 1 };
    const { data } = await call("Page.captureScreenshot", { format: "png", captureBeyondViewport: full, ...(clip ? { clip } : {}) });
    writeFileSync(join(outDir, `${name}.png`), Buffer.from(data, "base64"));
    console.log(`saved ${name}.png (${w}x${h} @2x)`);
    return data;
  };
  const go = async (url) => { await call("Page.navigate", { url }); await sleep(300); };
  const key = async (k, code = k, mods = 0) => {
    const vk = { Tab: 9, Enter: 13, Escape: 27 }[k] || 0;
    await call("Input.dispatchKeyEvent", { type: "keyDown", key: k, code, modifiers: mods, windowsVirtualKeyCode: vk, ...(k === "Enter" ? { text: "\r" } : {}) });
    await call("Input.dispatchKeyEvent", { type: "keyUp", key: k, code, modifiers: mods, windowsVirtualKeyCode: vk });
    await sleep(60);
  };
  const close = () => send("Target.closeTarget", { targetId });
  return { call, js, until, shot, go, key, close };
}
const overflow = (p) => p.js("document.documentElement.scrollWidth - innerWidth");

/* ---------- Start ---------- */
for (const [w, h] of [[1920, 1080], [1366, 768]]) {
  const p = await page(w, h);
  await p.go(`${base}/#/`);
  await sleep(3200);
  await p.shot(`start-${w}x${h}`);
  console.log(`  start ${w}: horizontal overflow ${await overflow(p)} px`);
  await p.close();
}
{ // frame strip of the animation, with a cursor pass through the word at the end
  const p = await page(1366, 768);
  await p.go(`${base}/#/`);
  const clip = await p.js(`(r => ({ x: Math.max(0, r.left - 40), y: Math.max(0, r.top - 24), width: r.width + 80, height: r.height + 40, scale: 0.5 }))(document.querySelector('#hero-word').getBoundingClientRect())`);
  const frame = async (label) => ({ label, data: (await p.call("Page.captureScreenshot", { format: "png", clip })).data });
  const frames = [];
  const t0 = Date.now();
  for (const at of [150, 600, 1000, 1400, 2000, 3200]) {
    await sleep(Math.max(0, at - (Date.now() - t0)));
    frames.push(await frame(`${at} ms`));
  }
  const cx = clip.x + clip.width * 0.42, cy = clip.y + clip.height / 2;
  await p.call("Input.dispatchMouseEvent", { type: "mouseMoved", x: cx - 40, y: cy });
  await sleep(120);
  await p.call("Input.dispatchMouseEvent", { type: "mouseMoved", x: cx, y: cy });
  await sleep(250);
  frames.push(await frame("cursor repels"));
  await p.call("Input.dispatchMouseEvent", { type: "mouseMoved", x: 1300, y: 740 });
  await sleep(1400);
  frames.push(await frame("springs back"));
  await p.close();
  const s = await page(1400, 222);
  await s.js(`document.body.style.cssText="margin:0;background:#f7f5f0;font:13px Segoe UI;color:#4a4740";
    document.body.innerHTML='<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px;padding:14px">' +
    ${JSON.stringify(frames)}.map(f => '<figure style="margin:0"><img style="width:100%;border:1px solid #e2ddd2;border-radius:6px" src="data:image/png;base64,'+f.data+'"><figcaption>'+f.label+'</figcaption></figure>').join('') + '</div>'; true`);
  await sleep(400);
  await s.shot("start-animation-frames");
  await s.close();
  const r = await page(1366, 768, { reduce: true });
  await r.go(`${base}/#/`);
  await sleep(800);
  await r.shot("start-1366x768-reduced-motion");
  await r.close();
}

/* ---------- Live (mid-run) and reconnect ---------- */
const p = await page(1366, 768);
await p.go(`${base}/#/`);
await sleep(500);
const jobId = await p.js(`fetch("/api/runs", {method:"POST", headers:{"Content-Type":"application/json"},
  body: JSON.stringify({idea_id:"${idea}", as_of:"2026-12-01", snapshot:"${SNAPSHOTS[idea]}", mode:"offline"})}).then(r=>r.json()).then(j=>j.job_id)`);
console.log(`job ${jobId} (${idea} replay)`);
await p.go(`${base}/#/run/${jobId}`);
await p.until(`document.querySelectorAll('.node.done').length >= 3`, 400000);
await sleep(600);
await p.shot("live-1366x768-midrun");
const before = await p.js(`document.querySelector('#live-sub').textContent`);
await p.call("Page.reload");
await sleep(1500);
const after = await p.js(`[document.querySelector('#live-h').textContent, document.querySelector('#live-sub').textContent, location.hash]`);
console.log(`  reload mid-run: before "${before}" -> after "${after[1]}" (${after[0]}) ${after[2].includes(jobId) ? "same job" : "DIFFERENT JOB"}`);
const p2 = await page(1920, 1080);
await p2.go(`${base}/#/run/${jobId}`);
await sleep(1500);
await p2.shot("live-1920x1080-midrun");
await p2.close();
await p.until(`!!document.querySelector('#open-results:not([aria-disabled])')`, 600000);
await sleep(1200);
await p.shot("live-1366x768-finished");
const job = await p.js(`fetch("/api/runs/${jobId}").then(r=>r.json())`);
console.log(`  finished: status ${job.status}, elapsed ${job.elapsed_s} s, llm_calls ${JSON.stringify(job.llm_calls)}`);
await p.close();

/* ---------- Results, drawer, evidence, report ---------- */
for (const [w, h] of [[1920, 1080], [1366, 768]]) {
  const q = await page(w, h);
  await q.go(`${base}/#/results/${jobId}`);
  await q.until(`!!document.querySelector('.row')`);
  await sleep(1800);
  await q.shot(`results-${w}x${h}`);
  console.log(`  results ${w}: horizontal overflow ${await overflow(q)} px`);
  await q.js(`document.querySelector('#timeline').scrollIntoView({block:'start'}); scrollBy(0,-80); true`);
  await sleep(1600);
  await q.shot(`results-${w}x${h}-timeline`);
  await q.js(`document.querySelector('.row[data-gap="${gap}"]').click(); true`);
  await sleep(1500);
  await q.shot(`results-${w}x${h}-drawer`);
  if (w === 1366) {
    await q.js(`document.querySelector('#drawer .cond summary')?.click(); true`);
    await sleep(900);
    await q.shot(`results-1366x768-drawer-condition`);
    await q.key("Escape", "Escape");
    await sleep(400);
    await q.shot(`results-1366-fullpage`, true);
  }
  await q.close();
}
{ // keyboard path on Results
  const q = await page(1366, 768);
  await q.go(`${base}/#/results/${jobId}`);
  await q.until(`!!document.querySelector('.row')`);
  await sleep(800);
  const seen = [];
  for (let i = 0; i < 16; i++) {
    await q.key("Tab", "Tab");
    seen.push(await q.js(`(e => e ? (e.getAttribute('aria-label') || e.textContent || e.tagName).trim().replace(/\\s+/g,' ').slice(0,40) : '')(document.activeElement)`));
  }
  console.log(`  tab order: ${seen.join(" | ")}`);
  await q.js(`document.querySelector('.row').focus(); true`);
  await q.key("Enter", "Enter");
  await sleep(500);
  const open = await q.js(`!document.querySelector('#drawer').hidden && document.activeElement.id`);
  await q.key("Escape", "Escape");
  await sleep(500);
  const back = await q.js(`document.activeElement.classList.contains('row') && document.querySelector('#drawer').hidden`);
  console.log(`  keyboard: Enter on a gap row opens the drawer (focus ${open}); Escape closes it and returns focus: ${back}`);
  await q.close();
}
for (const [w, h] of [[1366, 768], [1920, 1080]]) {
  const q = await page(w, h);
  await q.go(`${base}/#/evidence/${jobId}/gaps`);
  await q.until(`!!document.querySelector('.ev-item')`);
  await sleep(1200);
  await q.shot(`evidence-${w}x${h}-gaps`);
  console.log(`  evidence ${w}: horizontal overflow ${await overflow(q)} px`);
  if (w === 1366) {
    for (const t of ["anticipation", "limits", "method"]) {
      await q.js(`document.querySelector('[data-k="${t}"]').click(); true`);
      await sleep(700);
      await q.shot(`evidence-1366x768-${t}`);
    }
  }
  await q.go(`${base}/#/report/${jobId}`);
  await q.until(`!!document.querySelector('.md')`);
  await sleep(600);
  await q.shot(`report-${w}x${h}`);
  console.log(`  report ${w}: horizontal overflow ${await overflow(q)} px`);
  await q.close();
}

const external = [...new Set(requests)].filter((u) => !/^(https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:\d+)?\/|data:|about:)/.test(u));
console.log(`requests: ${requests.length}, unique ${new Set(requests).size}; leaving localhost: ${external.length}`);
external.forEach((u) => console.log("  EXTERNAL", u));
ws.close(); proc.kill();
process.exit(external.length ? 1 : 0);
