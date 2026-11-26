/** EAR blink rate + PERCLOS — mirrors eye/blink.py ideas in the browser. */

const EAR_R = [33, 160, 158, 133, 153, 144];
const EAR_L = [362, 385, 387, 263, 373, 380];
const BLINK_MIN_S = 0.06;
const BLINK_MAX_S = 0.8;
// Clearly shut, not the blink-onset gate (0.72). Those two used to sit next to each other,
// so a normal blink was counted as eyes-closed time.
const SHUT_FRAC = 0.5;

export class BlinkTracker {
  constructor() {
    this.reset();
  }

  reset() {
    this.lastT = null;
    this.events = [];
    this.closed = false;
    this.closeStart = null;
    this.earOpen = null;
    this.history = [];
    this.perclos = null;
    this.rate = null;
  }

  update(landmarks, tSec) {
    const ear = landmarks && meanEar(landmarks);
    if (!Number.isFinite(tSec) || !Number.isFinite(ear)) {
      this.reset();
      return { ear: null, rate: null, perclos: null, closed: false };
    }
    if (this.lastT != null && (tSec <= this.lastT || tSec - this.lastT > 0.5)) this.reset();
    const dt = this.lastT == null ? 0 : tSec - this.lastT;
    this.lastT = tSec;
    this.history.push({ t: tSec, dt, ear, blink: false });
    const cut = tSec - 60;
    while (this.history.length && this.history[0].t < cut) this.history.shift();

    const recent = this.history.filter((h) => tSec - h.t <= 20).map((h) => h.ear);
    if (!this.closed && recent.length >= 10) {
      const sorted = [...recent].sort((a, b) => a - b);
      this.earOpen = percentile(sorted, 75);
    }
    const open = this.earOpen ?? Math.max(ear, 0.22);
    const thr = open * 0.72;

    if (!this.closed && ear < thr) {
      this.closed = true;
      this.closeStart = tSec;
    } else if (this.closed && ear >= thr * 1.05) {
      const start = this.closeStart ?? tSec;
      const dur = tSec - start;
      if (dur >= BLINK_MIN_S && dur <= BLINK_MAX_S) this.events.push(tSec);
      if (dur >= 0.04 && dur <= BLINK_MAX_S) this.markBlink(start, tSec);
      this.closed = false;
      this.closeStart = null;
    }

    while (this.events.length && this.events[0] < tSec - 60) this.events.shift();
    const span = tSec - this.history[0].t;
    // Publish a rate after ~8 s so a 60 s session still ends with a blink reading
    // even if the first moments were settling.
    this.rate = span >= 8 ? Math.round((this.events.length * 60) / span) : null;

    const pendingBlink =
      this.closed && this.closeStart != null && tSec - this.closeStart <= BLINK_MAX_S;
    const win = this.history.filter((h) => tSec - h.t <= 30);
    if (win.length > 5 && this.earOpen) {
      const shutThr = this.earOpen * SHUT_FRAC;
      let denom = 0;
      let shut = 0;
      for (const h of win) {
        if (h.blink) continue;
        if (pendingBlink && h.t >= this.closeStart) continue;
        denom += h.dt;
        if (h.ear < shutThr) shut += h.dt;
      }
      this.perclos = denom >= 0.5 ? shut / denom : null;
    }

    return { ear, rate: this.rate, perclos: this.perclos, closed: this.closed };
  }

  markBlink(start, end) {
    for (const h of this.history) {
      if (h.t >= start - 1e-4 && h.t <= end + 1e-4) h.blink = true;
    }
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
