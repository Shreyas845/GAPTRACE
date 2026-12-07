// Start and Live screenshots and checks for the Phase 5U polish, with no npm packages.
// Drives the Chromium that Playwright installed, over the DevTools protocol, using Node's
// built-in WebSocket (Node 22 or later). Against a running `gaptrace serve`, it:
//   - shoots Start at 1366x768 and 1920x1080 (and the reduced-motion fallback), and checks
//     that the header logo is hidden, that no hanging piece overlaps the content, that the
//     mobile is hidden below 1100px and static under reduced motion;
//   - replays a stored run on Live, watches the feed with a MutationObserver (the child count
//     must never drop to 0 and no existing row may be removed or re-created), saves a strip
//     of 10 feed frames, and shoots Live mid-run and finished at 1366x768 and 1920x1080;
//   - checks horizontal overflow, the feed's hidden scrollbar and a keyboard path;
//   - lists every request and exits 1 if any leaves localhost or a check fails.
// PNGs are saved at deviceScaleFactor 2.
//
//   node scripts/ui_live_shots.mjs http://127.0.0.1:8767 docs/ui_screens_polish R-01M98PFV6GBKY4JGH4Z4XXNAJ9
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [, , base = "http://127.0.0.1:8765", outDir = "docs/ui_screens_polish", runId = "R-01M98PFV6GBKY4JGH4Z4XXNAJ9"] = process.argv;
const local = process.env.LOCALAPPDATA || "";
const chrome = process.env.GAPTRACE_CHROME || [
  join(local, "ms-playwright", "chromium_headless_shell-1228", "chrome-headless-shell-win64", "chrome-headless-shell.exe"),
  join(local, "ms-playwright", "chromium-1228", "chrome-win64", "chrome.exe"),
].find(existsSync);
if (!chrome) { console.error("No Chromium found; set GAPTRACE_CHROME."); process.exit(2); }

const port = 9334;
const proc = spawn(chrome, ["--headless", "--disable-gpu", "--no-first-run",
  `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(join(tmpdir(), "gt-ui-"))}`, "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const failures = [];
const check = (ok, what) => { console.log(`  ${ok ? "ok  " : "FAIL"} ${what}`); if (!ok) failures.push(what); };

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
  const shot = async (name) => {
    const { data } = await call("Page.captureScreenshot", { format: "png" });
    writeFileSync(join(outDir, `${name}.png`), Buffer.from(data, "base64"));
    console.log(`saved ${name}.png (${w}x${h} @2x)`);
  };
  const go = async (url) => { await call("Page.navigate", { url }); await sleep(300); };
  const key = async (k, code = k, mods = 0) => {
    const vk = { Tab: 9, Enter: 13, Escape: 27, ArrowDown: 40, ArrowUp: 38, End: 35, Home: 36 }[k] || 0;
    await call("Input.dispatchKeyEvent", { type: "rawKeyDown", key: k, code, modifiers: mods, windowsVirtualKeyCode: vk });
    await call("Input.dispatchKeyEvent", { type: "keyUp", key: k, code, modifiers: mods, windowsVirtualKeyCode: vk });
    await sleep(80);
  };
  const close = () => send("Target.closeTarget", { targetId });
  return { call, js, until, shot, go, key, close };
}
const overflow = (p) => p.js("document.documentElement.scrollWidth - document.documentElement.clientWidth");
const focused = `(e => e ? (e.id ? '#' + e.id + ' ' : '') + (e.getAttribute('aria-label') || e.textContent || e.tagName).trim().replace(/\\s+/g,' ').slice(0,36) : '')(document.activeElement)`;

/* ---------- Start ---------- */
// Rects a hanging piece must not touch: the drawn title, tagline, input, chips and claims.
const OVERLAPS = `(() => {
  const r = (e) => e && e.getBoundingClientRect();
  const boxes = ['#hero-word', '.tagline', '#ask', '#stored', '#examples', '.claims']
    .map((s) => r(document.querySelector(s))).filter((b) => b && b.width && b.height);
  const pieces = [...document.querySelectorAll('.m-hang')].filter((e) => getComputedStyle(e).display !== 'none'
    && getComputedStyle(e).visibility !== 'hidden').map((e) => r(e.querySelector('.m-shape, .m-card')));
  const hit = (a, b) => a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
  const d = document.querySelector('#hero-word').dataset.drawn;   // the drawn word's box, set by start.js
  const [l, t, rr, b] = d ? d.split(',').map(Number) : [];
  const word = d ? { left: l, top: t, right: rr, bottom: b } : r(document.querySelector('#hero-word'));
  return { pieces: pieces.length, overlaps: pieces.filter((p) => boxes.slice(1).some((b) => hit(p, b))).length,
    titleOverlaps: pieces.filter((p) => hit(p, word)).length,
    cards: [...document.querySelectorAll('.m-card')].filter((c) => c.offsetParent).map((c) => {
      const q = c.querySelector('.m-q'); return q.scrollWidth <= q.clientWidth ? 'full' : 'cut'; }) };
})()`;
for (const [w, h] of [[1366, 768], [1920, 1080]]) {
  console.log(`Start ${w}x${h}`);
  const p = await page(w, h);
  await p.go(`${base}/#/`);
  await p.until(`document.querySelectorAll('#examples button, #examples a').length > 0`);
  await sleep(3200);
  await p.shot(`start-${w}x${h}`);
  check(await overflow(p) <= 0, `no horizontal scroll (overflow ${await overflow(p)} px)`);
  check(await p.js(`getComputedStyle(document.querySelector('.brand')).display === 'none'`), "header logo hidden on Start");
  const o = await p.js(OVERLAPS);
  console.log(`  mobile: ${o.pieces} pieces shown, cards ${JSON.stringify(o.cards)}`);
  check(o.pieces >= 5 && o.pieces <= 7, "5 to 7 hanging pieces shown");
  check(o.overlaps === 0, "no piece overlaps the tagline, input, chips or claims");
  check(o.titleOverlaps === 0, "no piece overlaps the title");
  check(await p.js(`getComputedStyle(document.querySelector('.m-swing')).animationName === 'sway'`), "pieces sway");
  if (w === 1366) {
    const tabs = [];
    for (let i = 0; i < 5; i++) { await p.key("Tab"); tabs.push(await p.js(focused)); }
    console.log(`  tab order: ${tabs.join(" | ")}`);
    check(!tabs.some((t) => /m-hang|mobile/.test(t)), "keyboard never lands on the mobile");
  }
  await p.close();
}
{
  console.log("Start 1080x768 and reduced motion");
  const n = await page(1080, 768);
  await n.go(`${base}/#/`);
  await sleep(1500);
  check(await n.js(`getComputedStyle(document.querySelector('.mobile')).display === 'none'`), "mobile hidden below 1100px");
  await n.close();
  const r = await page(1366, 768, { reduce: true });
  await r.go(`${base}/#/`);
  await sleep(1500);
  await r.shot("start-1366x768-reduced-motion");
  check(await r.js(`[...document.querySelectorAll('.m-swing')].every((e) => getComputedStyle(e).animationName === 'none')`), "reduced motion: no sway");
  await r.call("Input.dispatchMouseEvent", { type: "mouseMoved", x: 100, y: 100 });
  await sleep(200);
  check(await r.js(`!document.querySelector('.mobile').style.getPropertyValue('--px')`), "reduced motion: no parallax");
  await r.close();
  for (const route of ["#/stored/" + runId]) {
    const q = await page(1366, 768);
    await q.go(`${base}/${route}`);
    await sleep(1200);
    check(await q.js(`!document.querySelector('.mobile') && getComputedStyle(document.querySelector('.brand')).display !== 'none'`),
      "Live: no mobile, header logo shown");
    await q.close();
  }
}

/* ---------- Live: stored replay, feed watch and frame strip ---------- */
const WATCH = `(() => {
  const feed = document.querySelector('#feed');
  const st = window.__feed = { min: feed.children.length, removed: 0, recreated: 0, added: 0, rowMutations: 0, texts: new Set() };
  const rows = new WeakSet();
  [...feed.children].forEach((li) => { rows.add(li); st.texts.add(li.textContent); });
  new MutationObserver((list) => {
    for (const m of list) {
      if (m.target !== feed) { if (rows.has(m.target.closest?.('li') || m.target.parentElement?.closest('li'))) st.rowMutations++; continue; }
      m.removedNodes.forEach((n) => { if (!n.classList?.contains('feed-wait')) st.removed++; });
      m.addedNodes.forEach((n) => { st.added++; if (st.texts.has(n.textContent)) st.recreated++; st.texts.add(n.textContent); rows.add(n); });
    }
    st.min = Math.min(st.min, feed.children.length);
  }).observe(feed, { childList: true, subtree: true, characterData: true });
  const tick = () => { st.min = Math.min(st.min, feed.children.length); requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
  return true;
})()`;
const LIVE_LAYOUT = `(() => {
  const feed = document.querySelector('#feed'), btn = document.querySelector('#open-results');
  const e3 = [...document.querySelectorAll('.node')].find((n) => /E3/.test(n.textContent));
  const b = btn.getBoundingClientRect(), chip = document.querySelector('#export-chip').getBoundingClientRect();
  const hit = (a, c) => a.left < c.right && a.right > c.left && a.top < c.bottom && a.bottom > c.top;
  return { docH: document.documentElement.scrollHeight, vh: innerHeight, feedH: feed.clientHeight,
    scrollbar: getComputedStyle(feed).scrollbarWidth, gutter: feed.offsetWidth - feed.clientWidth,
    rowsVisible: Math.round(feed.clientHeight / (feed.querySelector('li')?.offsetHeight || 1)),
    e3Clear: !e3 || ![b, chip].some((r) => hit(r, e3.getBoundingClientRect())),
    quietRows: [...feed.children].filter((li) => /no event in the run log/i.test(li.textContent)).length };
})()`;
async function live(w, h, { frames = false } = {}) {
  console.log(`Live ${w}x${h} (replay of ${runId})`);
  const p = await page(w, h);
  await p.go(`${base}/#/stored/${runId}`);
  await p.until(`!!document.querySelector('#feed')`);
  await p.js(WATCH);
  const strip = [];
  let mid = false;
  const t0 = Date.now();
  for (let i = 0; !(await p.js(`!document.querySelector('#open-results').hasAttribute('aria-disabled')`)); i++) {
    if (Date.now() - t0 > 120000) { check(false, "replay finished within 2 minutes"); break; }
    if (!mid && await p.js(`document.querySelectorAll('.node.done').length >= 4`)) {
      mid = true;
      await sleep(400);
      await p.shot(`live-${w}x${h}-midrun`);
      check(await overflow(p) <= 0, `mid-run: no horizontal scroll (overflow ${await overflow(p)} px)`);
    }
    if (frames && strip.length < 10) {
      const clip = await p.js(`(r => ({ x: r.left, y: r.top, width: r.width, height: r.height, scale: 1 }))(document.querySelector('.feed-card').getBoundingClientRect())`);
      const { data } = await p.call("Page.captureScreenshot", { format: "png", clip });
      const n = await p.js(`document.querySelector('#feed').children.length`);
      strip.push({ label: `${((Date.now() - t0) / 1000).toFixed(1)} s · ${n} row${n === 1 ? "" : "s"}`, data });
    }
    await sleep(frames ? 1500 : 250);
  }
  await sleep(1400);
  await p.shot(`live-${w}x${h}-finished`);
  const st = await p.js(`(({ texts, ...s }) => s)(window.__feed)`);
  console.log(`  feed watch: ${JSON.stringify(st)}`);
  check(st.min >= 1, "feed child count never dropped to 0");
  check(st.removed === 0 && st.recreated === 0, "no existing row removed or re-created");
  check(st.rowMutations === 0, "existing rows never touched");
  const lay = await p.js(LIVE_LAYOUT);
  console.log(`  layout: ${JSON.stringify(lay)}`);
  check(await overflow(p) <= 0, `finished: no horizontal scroll (overflow ${await overflow(p)} px)`);
  check(lay.docH <= lay.vh, `uses the viewport without page scroll (${lay.docH} <= ${lay.vh})`);
  check(lay.scrollbar === "none" && lay.gutter === 0, "feed scrollbar hidden");
  check(lay.e3Clear, "button and export chip clear of the E3 label");
  check(lay.quietRows === 0, "no 'no event in the run log' rows");
  check(await p.js(`document.activeElement.id === 'open-results'`), "focus moves to Open the results when finished");
  if (w === 1366) {
    // Keyboard: the feed is reachable and scrolls with the arrow keys.
    await p.js(`document.querySelector('#feed').focus(); document.querySelector('#feed').scrollTop = 0; true`);
    const top0 = await p.js(`document.querySelector('#feed').scrollTop`);
    await p.key("End");
    await sleep(500);
    const top1 = await p.js(`document.querySelector('#feed').scrollTop`);
    const scrollable = await p.js(`(f => f.scrollHeight > f.clientHeight)(document.querySelector('#feed'))`);
    check(!scrollable || top1 > top0, `feed scrolls with the keyboard (scrollTop ${top0} -> ${top1}, scrollable ${scrollable})`);
    await p.js(`document.activeElement.blur(); true`);
    const tabs = [];
    for (let i = 0; i < 10; i++) { await p.key("Tab"); tabs.push(await p.js(focused)); }
    console.log(`  tab order: ${tabs.join(" | ")}`);
    check(tabs.some((t) => t.startsWith("#open-results")) && tabs.some((t) => t.startsWith("#feed")), "Tab reaches the button and the feed");
  }
  await p.close();
  return strip;
}
const strip = await live(1366, 768, { frames: true });
await live(1920, 1080);
{
  const s = await page(1400, 900);
  await s.js(`document.body.style.cssText="margin:0;overflow:hidden;background:#f7f5f0;font:13px Segoe UI;color:#4a4740";
    document.body.innerHTML='<div style="display:grid;grid-template-columns:repeat(2,1fr);gap:12px;padding:14px">' +
    ${JSON.stringify(strip)}.map(f => '<figure style="margin:0"><img style="width:100%;border:1px solid #e2ddd2;border-radius:6px" src="data:image/png;base64,'+f.data+'"><figcaption>'+f.label+'</figcaption></figure>').join('') + '</div>'; true`);
  await sleep(500);
  const hh = await s.js(`Math.ceil(document.body.firstElementChild.getBoundingClientRect().height)`);
  await s.call("Emulation.setDeviceMetricsOverride", { width: 1400, height: hh, deviceScaleFactor: 2, mobile: false });
  await sleep(200);
  await s.shot("live-feed-10-frames");
  await s.close();
  check(strip.length === 10, `10 feed frames (${strip.length})`);
}

/* ---------- Network audit ---------- */
const origin = new URL(base).origin;
const outside = requests.filter((u) => !u.startsWith(origin) && !u.startsWith("data:") && !u.startsWith("about:"));
console.log(`network: ${requests.length} requests, ${outside.length} outside ${origin}`);
outside.forEach((u) => console.log(`  ${u}`));
check(outside.length === 0, "no external requests");
ws.close();
proc.kill();
console.log(failures.length ? `${failures.length} check(s) failed` : "all checks passed");
process.exit(failures.length ? 1 : 0);
