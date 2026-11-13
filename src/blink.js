/** EAR blink rate + PERCLOS — mirrors eye/blink.py ideas in the browser. */

const EAR_R = [33, 160, 158, 133, 153, 144];
const EAR_L = [362, 385, 387, 263, 373, 380];

export class BlinkTracker {
  constructor() {
    this.events = []; // timestamps of blink ends
    this.closed = false;
    this.closeStart = null;
    this.earOpen = null;
    this.history = []; // { t, ear, closed }
    this.perclos = null;
    this.rate = null;
  }

  reset() {
    this.events = [];
    this.closed = false;
    this.closeStart = null;
    this.earOpen = null;
    this.history = [];
    this.perclos = null;
    this.rate = null;
  }

  update(landmarks, tSec) {
    const ear = meanEar(landmarks);
    if (ear == null) return { ear: null, rate: this.rate, perclos: this.perclos };

    this.history.push({ t: tSec, ear });
    const cut = tSec - 60;
    while (this.history.length && this.history[0].t < cut) this.history.shift();

    const recent = this.history.filter((h) => tSec - h.t <= 20).map((h) => h.ear);
    if (recent.length >= 10) {
      const sorted = [...recent].sort((a, b) => a - b);
      this.earOpen = percentile(sorted, 75);
    }
    const open = this.earOpen ?? Math.max(ear, 0.22);
    const thr = open * 0.72;

    if (!this.closed && ear < thr) {
      this.closed = true;
      this.closeStart = tSec;
    } else if (this.closed && ear >= thr * 1.05) {
      const dur = tSec - (this.closeStart ?? tSec);
      if (dur >= 0.06 && dur <= 0.8) this.events.push(tSec);
      this.closed = false;
      this.closeStart = null;
    }

    while (this.events.length && this.events[0] < tSec - 60) this.events.shift();
    this.rate = this.events.length;

    const win = this.history.filter((h) => tSec - h.t <= 30);
    if (win.length > 5 && this.earOpen) {
      const closedFrames = win.filter((h) => h.ear < this.earOpen * 0.75).length;
      this.perclos = closedFrames / win.length;
    }

    return { ear, rate: this.rate, perclos: this.perclos, closed: this.closed };
  }
}

function meanEar(landmarks) {
  const l = earFrom(landmarks, EAR_L);
  const r = earFrom(landmarks, EAR_R);
  if (l == null && r == null) return null;
  if (l == null) return r;
  if (r == null) return l;
  return (l + r) / 2;
}

function earFrom(landmarks, idx) {
  const pts = idx.map((i) => landmarks[i]).filter(Boolean);
  if (pts.length < 6) return null;
  const [p1, p2, p3, p4, p5, p6] = pts;
  const num = dist(p2, p6) + dist(p3, p5);
  const den = 2 * dist(p1, p4);
  if (den < 1e-6) return null;
  return num / den;
}

function dist(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.hypot(dx, dy);
}

function percentile(sorted, p) {
  const i = ((sorted.length - 1) * p) / 100;
  const lo = Math.floor(i);
  const hi = Math.ceil(i);
  if (lo === hi) return sorted[lo];
  return sorted[lo] * (hi - i) + sorted[hi] * (i - lo);
}
