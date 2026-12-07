// Start screen only: a hanging paper mobile in the free side margins. Each piece hangs on a
// thread from the top of the window and swings as a pendulum (rotation about the thread's
// top), with its own period. CSS transforms only; a few pixels of parallax toward the cursor.
// It is placed only where nothing else is: each side gets the space between the window edge
// and the nearest content box (headline, tagline, idea box, chips), and pieces that do not fit
// are left out. Hidden below 1100 px wide; static under prefers-reduced-motion.
import { reduced } from "./ui.js";

// Two verbatim, verified quotes from the stored demo runs (TH-I06 and TH-I01 evidence).
const QUOTES = ["which we leave for future works.", "Dependence on high-quality traffic data"];

// Muted palette colours (tokens.css hues, mixed toward paper in app.css).
const C = { indigo: "#4f46e5", teal: "#0e7490", amber: "#b45309", olive: "#3f6212", slate: "#5b6473" };

// side, position across the side (0 = window edge, 1 = content edge), thread length (px),
// piece, colour, swing amplitude (deg), period (s), parallax depth.
const PIECES = [
  { side: "l", at: 0.30, len: 132, kind: "diamond", c: C.indigo, a: 3.2, d: 6.8, z: 5 },
  { side: "l", at: 0.30, len: 268, kind: "card", q: 0, a: 1.6, d: 8.9, z: 3 },
  { side: "l", at: 0.84, len: 66, kind: "triangle", c: C.amber, a: 4.0, d: 5.6, z: 6 },
  { side: "l", at: 0.18, len: 372, kind: "diamond", c: C.teal, a: 2.6, d: 7.7, z: 2, small: true },
  { side: "r", at: 0.22, len: 92, kind: "triangle", c: C.olive, a: 3.6, d: 6.1, z: 6 },
  { side: "r", at: 0.55, len: 214, kind: "diamond", c: C.slate, a: 2.8, d: 7.3, z: 4 },
  { side: "r", at: 0.40, len: 300, kind: "card", q: 1, a: 1.4, d: 9.6, z: 2 },
];

const SIZE = { diamond: [40, 56], triangle: [48, 42] };

function shape(p) {
  const [w, h] = SIZE[p.kind];
  const s = p.small ? 0.72 : 1;
  const faces = p.kind === "diamond"
    ? `<polygon class="lt" points="20,0 0,22 20,22"/><polygon class="dk" points="20,0 40,22 20,22"/>
       <polygon class="dk" points="0,22 20,56 20,22"/><polygon class="lt" points="40,22 20,56 20,22"/>`
    : `<polygon class="lt" points="0,0 24,0 24,42"/><polygon class="dk" points="24,0 48,0 24,42"/>`;
  return `<svg class="m-shape" viewBox="0 0 ${w} ${h}" width="${w * s}" height="${h * s}" style="--c:${p.c}">${faces}</svg>`;
}

function card(p) {
  return `<div class="m-card"><span class="m-q">“${QUOTES[p.q]}”</span>
    <svg class="m-check" viewBox="0 0 16 16"><path d="M3.5 8.5l3 3 6-7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg></div>`;
}

export class PaperMobile {
  constructor(avoid) {
    this.avoid = avoid;                 // () => content boxes to keep clear of
    this.el = document.createElement("div");
    this.el.className = "mobile";
    this.el.setAttribute("aria-hidden", "true");
    this.el.innerHTML = PIECES.map((p, i) => `
      <div class="m-hang ${p.kind === "card" ? "is-card" : ""}" data-i="${i}" style="--len:${p.len}px;--a:${p.a}deg;--d:${p.d}s;--z:${p.z};--delay:${-(i * 1.7) % p.d}s">
        <div class="m-swing"><span class="m-thread"></span>${p.kind === "card" ? card(p) : shape(p)}</div>
      </div>`).join("");
    document.body.append(this.el);
    this.hangs = [...this.el.children];
    this.place = () => { clearTimeout(this.t); this.t = setTimeout(() => this.layout(), 80); };  // after the title re-forms
    addEventListener("resize", this.place);
    this.layout();
    if (!reduced()) {
      let raf = 0, x = 0, y = 0;
      this.move = (e) => {
        x = (e.clientX / innerWidth) * 2 - 1; y = (e.clientY / innerHeight) * 2 - 1;
        raf ||= requestAnimationFrame(() => {
          raf = 0;
          this.el.style.setProperty("--px", x.toFixed(3));
          this.el.style.setProperty("--py", y.toFixed(3));
        });
      };
      addEventListener("pointermove", this.move, { passive: true });
    }
  }

  layout() {
    const gap = 24, edge = 10, W = document.documentElement.clientWidth;   // no scrollbar
    const boxes = this.avoid().filter((r) => r.width > 0);
    if (!boxes.length || innerWidth < 1100) { this.el.hidden = true; return; }
    this.el.hidden = false;
    // Free width on one side between y0 and y1: from the window edge to the nearest content
    // box that reaches into that band (the whole side when none does).
    const freeIn = (side, y0, y1) => {
      const hit = boxes.filter((r) => r.bottom > y0 && r.top < y1);
      if (!hit.length) return W / 2;
      return side === "l" ? Math.min(...hit.map((r) => r.left)) - gap : W - Math.max(...hit.map((r) => r.right)) - gap;
    };
    const k = Math.min(1.45, Math.max(1, innerHeight / 768));   // taller windows, longer threads
    this.hangs.forEach((h, i) => {
      const p = { ...PIECES[i], len: Math.round(PIECES[i].len * k) };
      h.style.setProperty("--len", `${p.len}px`);
      const ph = p.kind === "card" ? 44 : SIZE[p.kind][1] * (p.small ? 0.72 : 1);
      const y1 = p.len + ph + 8;
      // how far the swing and the parallax carry the piece sideways
      const slack = y1 * Math.sin((p.a * Math.PI) / 180) + p.z + 2;
      const band = freeIn(p.side, p.len - 4, y1) - slack;      // where the piece hangs
      const thread = freeIn(p.side, 0, p.len) - slack;          // where its thread runs
      // a card takes the room it has, up to 260 px (its quote ends with an ellipsis if longer)
      const w = p.kind === "card" ? Math.min(260, band - edge) : SIZE[p.kind][0] * (p.small ? 0.72 : 1);
      const lo = edge + w / 2, hi = Math.min(band - w / 2, thread);
      if ((p.kind === "card" && w < 150) || hi < lo || y1 > innerHeight - 8) { h.hidden = true; return; }
      h.hidden = false;
      const cx = lo + (hi - lo) * p.at;                          // from the window edge
      h.style.left = p.side === "l" ? `${cx}px` : `${W - cx}px`;
      if (p.kind === "card") h.style.setProperty("--cardw", `${w}px`);
    });
  }

  destroy() {
    removeEventListener("resize", this.place);
    clearTimeout(this.t);
    if (this.move) removeEventListener("pointermove", this.move);
    this.el.remove();
  }
}
