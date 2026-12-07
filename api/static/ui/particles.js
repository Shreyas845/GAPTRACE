// Start-screen particle field: dots drift, then converge into a word; the cursor repels them
// and they spring back. At most 1500 particles; the loop pauses when the tab is hidden and
// sleeps once the dots settle. Under prefers-reduced-motion the word is drawn once, static.

const MAX = 1500;
const REPEL_R = 96;

export class ParticleField {
  constructor(canvas, anchor) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.anchor = anchor;              // () => DOMRect where the word sits
    this.pointer = { x: -1e4, y: -1e4, active: false };
    this.raf = 0;
    this.awake = false;
    this.text = "";
    this.reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.onResize = () => this.resize();
    this.onMove = (e) => { this.pointer = { x: e.clientX, y: e.clientY, active: true }; this.wake(); };
    this.onLeave = () => { this.pointer.active = false; this.pointer.x = -1e4; this.wake(); };
    this.onVis = () => (document.hidden ? this.pause() : this.wake());
    addEventListener("resize", this.onResize);
    addEventListener("pointermove", this.onMove, { passive: true });
    document.addEventListener("pointerleave", this.onLeave);
    document.addEventListener("visibilitychange", this.onVis);
    this.resize(false);
  }

  resize(retarget = true) {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    this.w = innerWidth; this.h = innerHeight;
    this.canvas.width = Math.round(this.w * dpr);
    this.canvas.height = Math.round(this.h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const n = Math.min(MAX, Math.floor((this.w * this.h) / 700));
    if (!this.x || this.x.length !== n) this.alloc(n);
    if (retarget && this.text) this.form(this.text, { keep: true });
    else if (this.reduced) this.draw();
  }

  alloc(n) {
    this.n = n;
    for (const k of ["x", "y", "vx", "vy", "tx", "ty", "ph"]) this[k] = new Float32Array(n);
    this.has = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      this.x[i] = Math.random() * this.w; this.y[i] = Math.random() * this.h;
      this.vx[i] = (Math.random() - 0.5) * 0.6; this.vy[i] = (Math.random() - 0.5) * 0.6;
      this.ph[i] = Math.random() * Math.PI * 2;
    }
  }

  /** Points inside the word, sampled on a grid sized so they roughly use the particles. */
  sample(text) {
    const r = this.anchor();
    const w = Math.max(10, Math.round(r.width)), h = Math.max(10, Math.round(r.height));
    const off = document.createElement("canvas");
    off.width = w; off.height = h;
    const c = off.getContext("2d", { willReadFrequently: true });
    let size = h * 0.86;
    const font = (s) => `700 ${s}px "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif`;
    c.font = font(size);
    while (c.measureText(text).width > w * 0.96 && size > 12) { size *= 0.94; c.font = font(size); }
    c.textAlign = "center"; c.textBaseline = "middle"; c.fillStyle = "#000";
    c.fillText(text, w / 2, h / 2 + size * 0.04);
    const data = c.getImageData(0, 0, w, h).data;
    let filled = 0;
    for (let i = 3; i < data.length; i += 16) if (data[i] > 128) filled++;
    const area = filled * 4;
    const step = Math.max(2.2, Math.sqrt(area / (this.n * 0.82)));
    const pts = [];
    for (let y = step / 2; y < h; y += step) {
      for (let x = step / 2; x < w; x += step) {
        if (data[(Math.floor(y) * w + Math.floor(x)) * 4 + 3] > 128) pts.push([r.left + x, r.top + y]);
      }
    }
    // the drawn word's extent (page layout code keeps other things clear of it)
    if (pts.length) {
      const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
      this.box = { left: Math.min(...xs), right: Math.max(...xs), top: Math.min(...ys), bottom: Math.max(...ys) };
      this.box.width = this.box.right - this.box.left;
    }
    for (let i = pts.length - 1; i > 0; i--) { const j = (Math.random() * (i + 1)) | 0; [pts[i], pts[j]] = [pts[j], pts[i]]; }
    return pts.slice(0, this.n);
  }

  form(text, { keep = false, drift = 0 } = {}) {
    this.text = text;
    const pts = this.sample(text);
    const order = Array.from({ length: this.n }, (_, i) => i);
    if (!keep) for (let i = order.length - 1; i > 0; i--) { const j = (Math.random() * (i + 1)) | 0; [order[i], order[j]] = [order[j], order[i]]; }
    this.has.fill(0);
    pts.forEach(([px, py], k) => { const i = order[k]; this.tx[i] = px; this.ty[i] = py; this.has[i] = 1; });
    this.formAt = performance.now() + drift;
    if (this.reduced) {
      for (let i = 0; i < this.n; i++) if (this.has[i]) { this.x[i] = this.tx[i]; this.y[i] = this.ty[i]; }
      this.draw();
      return;
    }
    this.wake();
  }

  /** Converge into a new word; resolves when the dots have (mostly) arrived. */
  morph(text) {
    this.form(text);
    return new Promise((res) => setTimeout(res, this.reduced ? 0 : 1250));
  }

  wake() {
    if (this.reduced || this.awake || document.hidden) return;
    this.awake = true;
    this.calm = 0;
    const tick = () => {
      if (!this.awake) return;
      const moving = this.step(performance.now());
      this.draw();
      this.calm = moving ? 0 : this.calm + 1;
      if (this.calm > 90 && !this.pointer.active) { this.awake = false; return; } // settled: sleep
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  pause() { this.awake = false; cancelAnimationFrame(this.raf); }

  step(now) {
    const forming = now >= this.formAt;
    const { x, y, vx, vy, tx, ty, has, ph } = this;
    const px = this.pointer.x, py = this.pointer.y, R2 = REPEL_R * REPEL_R;
    let energy = 0;
    for (let i = 0; i < this.n; i++) {
      if (has[i] && forming) {
        vx[i] += (tx[i] - x[i]) * 0.018; vy[i] += (ty[i] - y[i]) * 0.018;
        vx[i] *= 0.86; vy[i] *= 0.86;
      } else {             // free drift, a slow wobble
        ph[i] += 0.01;
        vx[i] = vx[i] * 0.98 + Math.cos(ph[i]) * 0.012; vy[i] = vy[i] * 0.98 + Math.sin(ph[i] * 1.3) * 0.012;
      }
      const dx = x[i] - px, dy = y[i] - py, d2 = dx * dx + dy * dy;
      if (d2 < R2 && d2 > 0.01) {
        const d = Math.sqrt(d2), f = (1 - d / REPEL_R) ** 2 * 2.6;
        vx[i] += (dx / d) * f; vy[i] += (dy / d) * f;
      }
      x[i] += vx[i]; y[i] += vy[i];
      if (!has[i] || !forming) {
        if (x[i] < -10) x[i] = this.w + 10; else if (x[i] > this.w + 10) x[i] = -10;
        if (y[i] < -10) y[i] = this.h + 10; else if (y[i] > this.h + 10) y[i] = -10;
      }
      energy += Math.abs(vx[i]) + Math.abs(vy[i]);
    }
    return !forming || energy / this.n > 0.02;
  }

  draw() {
    const c = this.ctx;
    c.clearRect(0, 0, this.w, this.h);
    c.fillStyle = "rgba(79, 70, 229, 0.82)";
    c.beginPath();
    for (let i = 0; i < this.n; i++) if (this.has[i]) { c.moveTo(this.x[i] + 1.5, this.y[i]); c.arc(this.x[i], this.y[i], 1.5, 0, 6.2832); }
    c.fill();
    c.fillStyle = "rgba(60, 52, 40, 0.22)";
    c.beginPath();
    for (let i = 0; i < this.n; i++) if (!this.has[i]) { c.moveTo(this.x[i] + 1.2, this.y[i]); c.arc(this.x[i], this.y[i], 1.2, 0, 6.2832); }
    c.fill();
  }

  destroy() {
    this.pause();
    removeEventListener("resize", this.onResize);
    removeEventListener("pointermove", this.onMove);
    document.removeEventListener("pointerleave", this.onLeave);
    document.removeEventListener("visibilitychange", this.onVis);
    this.ctx.clearRect(0, 0, this.w, this.h);
  }
}
