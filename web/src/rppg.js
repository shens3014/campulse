/** POS rPPG + spectral HR / SQI / RR / peak IBIs. Browser research prototype. */

export const ROI_REGIONS = {
  forehead: [109, 10, 338, 297, 332, 333, 299, 337, 151, 108, 69, 104, 103, 67],
  cheekL: [50, 101, 118, 117, 123, 187, 205, 36],
  cheekR: [280, 330, 347, 346, 352, 411, 425, 266],
};

const FS = 30;
const UPDATE_SEC = 0.5;
const MIN_SQI = 0.3;
const MOTION_LIMIT = 0.06;
const MAX_JUMP_BPM = 15;
const MAX_GAP_SEC = 0.5;
const EXPOSURE_JUMP = 0.12;
const REGION_WEIGHT = { forehead: 0.5, cheekL: 0.25, cheekR: 0.25 };
const RR_MIN_SEC = 20;
const RR_MIN_IBI = 20;
const RR_FS = 4;
const RR_LO = 0.08;
const RR_HI = 0.5;
const RR_MIN_BPM = 6;
const RR_MAX_BPM = 30;
const RR_MIN_PEAK_FRAC = 0.45;
const RR_EDGE_HZ = 0.03;
const RR_MIN_IBI_SD = 0.012;
const RMSSD_MIN_SEC = 30;
const RMSSD_MIN_SQI = 0.45;
const RMSSD_MIN_IBI = 15;
const RMSSD_MIN_COVERAGE = 0.7;
const PEAK_PROM_FRAC = 0.45;

export class RppgEngine {
  constructor({ adaptiveRegions = false, windowSec = 8, sessionSec = 60, minSec = 2.5, minHz = 0.7, maxHz = 3.0 } = {}) {
    this.adaptiveRegions = adaptiveRegions;
    this.windowSec = windowSec;
    this.sessionSec = sessionSec;
    this.minSec = minSec;
    this.minHz = minHz;
    this.maxHz = maxHz;
    this.reset();
  }

  reset() {
    this.samples = []; // { t, r, g, b, cx, cy, scale }
    this.frameQuality = null;
    this.hrHistory = []; // { t, hr } smoothed, accepted only
    this.tracked = null;
    this.recent = [];
    this.lastEst = null;
    this.lastEstT = -Infinity;
  }

  pushFrame(landmarks, imageData, width, height, tSec, includePulse = true) {
    const rgb = meanSkinRgb(landmarks, imageData, width, height);
    const pose = facePose(landmarks);
    this.frameQuality = rgb && { scale: pose.scale, regions: rgb.regions };
    if (!rgb || !includePulse) return null;
    this.appendSample(tSec, rgb, pose);
    return rgb;
  }

  /** RGB means already averaged over skin. Used by the camera path and synthetic checks. */
  appendSample(tSec, rgb, pose = {}) {
    const prev = this.samples.at(-1);
    if (prev && Math.abs(rgb.g - prev.g) / Math.max(prev.g, 1) > EXPOSURE_JUMP) {
      this.samples = [];
      this.tracked = null;
      this.recent = [];
    }
    this.samples.push({
      t: tSec,
      r: rgb.r,
      g: rgb.g,
      b: rgb.b,
      cx: pose.cx ?? null,
      cy: pose.cy ?? null,
      scale: pose.scale ?? null,
      stable: true,
      regions: this.adaptiveRegions ? rgb.regions : null,
    });
    if (motionScore(this.samples, tSec) > MOTION_LIMIT) {
      this.samples[this.samples.length - 1].stable = false;
    }
    const cutoff = tSec - this.sessionSec;
    while (this.samples.length && this.samples[0].t < cutoff) this.samples.shift();
  }

  estimate(nowSec) {
    if (this.lastEst && nowSec - this.lastEstT < UPDATE_SEC) {
      return { ...this.lastEst, fresh: false };
    }
    this.lastEst = this.compute(nowSec);
    this.lastEstT = nowSec;
    return { ...this.lastEst, fresh: true };
  }

  pulseEstimate(samples, options) {
    if (!this.adaptiveRegions) return analyze(samples, options);
    const candidates = [];
    for (const key of Object.keys(ROI_REGIONS)) {
      const trace = [];
      let coverage = 0;
      for (const sample of samples) {
        const region = sample.regions?.[key];
        if (!region || region.skinFraction < 0.15 || region.luma < 40 || region.luma > 225) continue;
        trace.push({ t: sample.t, ...region });
        coverage += region.skinFraction;
      }
      // Compare regions over the same window, without bridging extended occlusions.
      if (trace.length < 0.8 * samples.length ||
          trace[0].t - samples[0].t > MAX_GAP_SEC ||
          samples.at(-1).t - trace.at(-1).t > MAX_GAP_SEC ||
          trace.some((v, i) => i > 0 && v.t - trace[i-1].t > MAX_GAP_SEC)) continue;
      const candidate = analyze(trace, options);
      if (candidate.rawHr != null && candidate.sqi >= MIN_SQI) {
        candidates.push({ ...candidate, weight: candidate.sqi * coverage / trace.length });
      }
    }
    let best = null;
    for (const candidate of candidates) {
      const peers = candidates.filter(p => Math.abs(p.rawHr - candidate.rawHr) <= 5);
      if (peers.length < 2) continue;
      const weight = peers.reduce((sum, p) => sum + p.weight, 0);
      if (!best || weight > best.weight) {
        const strongest = peers.reduce((a, b) => a.weight >= b.weight ? a : b);
        best = { ...strongest, rawHr: peers.reduce((sum,p) => sum + p.rawHr*p.weight, 0)/weight, weight };
      }
    }
    return best ?? { rawHr: null, sqi: 0, bvp: [] };
  }

  /** Full-session spectrum on the longest stable stretch. Null when it is too short or weak. */
  sessionReading({ relax = false } = {}) {
    const seg = longestSegment(this.samples.filter((s) => s.stable), MAX_GAP_SEC);
    const duration = seg.length > 1 ? seg[seg.length - 1].t - seg[0].t : 0;
    const minSamples = relax ? 150 : 200;
    const minDur = relax ? 12 : 15;
    if (seg.length < minSamples || duration < minDur) return null;
    const est = this.pulseEstimate(seg, { minHz: this.minHz, maxHz: this.maxHz, tracked: null });
    if (est.rawHr == null || est.sqi < (relax ? 0.25 : MIN_SQI)) return null;
    const intervalsUsable = adequateSampling(seg, duration, relax ? 8 : 10);
    const hrv =
      intervalsUsable && est.sqi >= (relax ? 0.35 : RMSSD_MIN_SQI)
        ? assessVariability(est.bvp, FS, est.rawHr, duration, { relax })
        : null;
    const rr = intervalsUsable
      ? breathingRate(est.bvp, FS, est.rawHr, duration, { relax })
      : null;
    return {
      hr: est.rawHr,
      sqi: est.sqi,
      rr,
      hrvLevel: hrv?.level ?? null,
      duration,
    };
  }

  /**
   * Relative pulse-interval variability on the longest stable stretch.
   * Null until that stretch is at least 30 s and the peaks are clean.
   * The 12 s heart-rate window is never used: one missed beat there doubles RMSSD.
   */
  variabilityNow(stable = this.samples.filter((s) => s.stable), tailAnalysis = null) {
    const seg = longestSegment(stable, MAX_GAP_SEC);
    const duration = seg.length > 1 ? seg[seg.length - 1].t - seg[0].t : 0;
    if (duration < RMSSD_MIN_SEC || !adequateSampling(seg, duration)) return null;
    // Both segments are contiguous slices of the same ordered stable samples.
    const sameWindow = tailAnalysis && seg.length === tailAnalysis.samples.length &&
      seg[0] === tailAnalysis.samples[0] && seg.at(-1) === tailAnalysis.samples.at(-1);
    const est = sameWindow
      ? tailAnalysis.pulse
      : this.pulseEstimate(seg, { minHz: this.minHz, maxHz: this.maxHz, tracked: null });
    if (est.rawHr == null || est.sqi < RMSSD_MIN_SQI) return null;
    return assessVariability(est.bvp, FS, est.rawHr, duration);
  }

  compute(nowSec) {
    const motion = motionScore(this.samples, nowSec);
    const moving = motion > MOTION_LIMIT;
    const recent = this.samples.filter((s) => s.stable && nowSec - s.t <= this.windowSec);
    const seg = contiguousTail(recent, MAX_GAP_SEC);
    const n = seg.length;
    const duration = n > 1 ? seg[n - 1].t - seg[0].t : 0;
    if (n < 64 || duration < this.minSec || nowSec - seg.at(-1).t > MAX_GAP_SEC) {
      return {
        hr: this.tracked,
        rawHr: null,
        sqi: null,
        rr: null,
        hrvLevel: this.variabilityNow()?.level ?? null,
        warming: this.tracked == null,
        accepted: false,
        motion: moving,
        progress: Math.min(n / 64, duration / this.minSec),
      };
    }

    const est = this.pulseEstimate(seg, {
      minHz: this.minHz,
      maxHz: this.maxHz,
      tracked: this.tracked,
    });
    const accepted = est.rawHr != null && est.sqi >= MIN_SQI && !moving;

    if (accepted) {
      this.recent.push(est.rawHr);
      if (this.recent.length > 5) this.recent.shift();
      const med = median(this.recent);
      this.tracked = this.tracked == null ? med : this.tracked + 0.35 * (med - this.tracked);
      this.hrHistory.push({ t: nowSec, hr: this.tracked });
      while (this.hrHistory.length && this.hrHistory[0].t < nowSec - 120) this.hrHistory.shift();
    }

    const stable = this.samples.filter((s) => s.stable);
    const tail = contiguousTail(stable, MAX_GAP_SEC);
    const durationRR = tail.length > 1 ? tail.at(-1).t - tail[0].t : 0;
    let rr = null;
    let tailAnalysis = null;
    if (durationRR >= RR_MIN_SEC && adequateSampling(tail, durationRR)) {
      const pulse = this.pulseEstimate(tail, { minHz: this.minHz, maxHz: this.maxHz, tracked: null });
      tailAnalysis = { samples: tail, pulse };
      if (pulse.rawHr != null && pulse.sqi >= 0.35) rr = breathingRate(pulse.bvp, FS, pulse.rawHr, durationRR);
    }

    return {
      hr: this.tracked,
      rawHr: est.rawHr,
      sqi: est.sqi,
      rr,
      hrvLevel: this.variabilityNow(stable, tailAnalysis)?.level ?? null,
      warming: false,
      accepted,
      motion: moving,
      progress: 1,
    };
  }
}

export function convexHull(points) {
  const pts = [...points].sort((a, b) => a.x - b.x || a.y - b.y);
  if (pts.length < 3) return pts;
  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower.at(-2), lower.at(-1), p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper.at(-2), upper.at(-1), p) <= 0) upper.pop();
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

function insideConvex(hull, x, y) {
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i];
    const b = hull[(i + 1) % hull.length];
    if ((b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x) < 0) return false;
  }
  return true;
}

function isSkin(r, g, b) {
  const y = 0.299 * r + 0.587 * g + 0.114 * b;
  if (y < 35 || y > 245) return false;
  const cr = (r - y) * 0.713 + 128;
  const cb = (b - y) * 0.564 + 128;
  return cr >= 133 && cr <= 180 && cb >= 70 && cb <= 135;
}

function meanSkinRgb(landmarks, imageData, width, height) {
  const regions = {};
  let wr = 0;
  let wg = 0;
  let wb = 0;
  let wsum = 0;
  for (const [name, indices] of Object.entries(ROI_REGIONS)) {
    const mean = regionMean(landmarks, indices, imageData, width, height);
    if (!mean) continue;
    regions[name] = mean;
    const w = REGION_WEIGHT[name] ?? 0;
    wr += w * mean.r;
    wg += w * mean.g;
    wb += w * mean.b;
    wsum += w;
  }
  if (wsum <= 0) return null;
  return { r: wr / wsum, g: wg / wsum, b: wb / wsum, regions };
}

function regionMean(landmarks, indices, imageData, width, height) {
  const data = imageData.data;
  const pts = indices
    .map((i) => landmarks[i])
    .filter(Boolean)
    .map((p) => ({ x: p.x * width, y: p.y * height }));
  if (pts.length < 3) return null;
  const hull = convexHull(pts);
  const x0 = Math.max(0, Math.floor(Math.min(...hull.map((p) => p.x))));
  const x1 = Math.min(width - 1, Math.ceil(Math.max(...hull.map((p) => p.x))));
  const y0 = Math.max(0, Math.floor(Math.min(...hull.map((p) => p.y))));
  const y1 = Math.min(height - 1, Math.ceil(Math.max(...hull.map((p) => p.y))));
  const skin = { r: 0, g: 0, b: 0, n: 0 };
  const all = { r: 0, g: 0, b: 0, n: 0 };
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      if (!insideConvex(hull, x + 0.5, y + 0.5)) continue;
      const i = (y * width + x) * 4;
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      all.r += r;
      all.g += g;
      all.b += b;
      all.n++;
      if (isSkin(r, g, b)) {
        skin.r += r;
        skin.g += g;
        skin.b += b;
        skin.n++;
      }
    }
  }
  const acc = skin.n >= 20 ? skin : all;
  if (acc.n < 20) return null;
  return { r: acc.r / acc.n, g: acc.g / acc.n, b: acc.b / acc.n,
    skinFraction: skin.n / all.n, luma: (0.299 * all.r + 0.587 * all.g + 0.114 * all.b) / all.n };
}

function facePose(landmarks) {
  const nose = landmarks[1];
  const l = landmarks[234];
  const r = landmarks[454];
  if (!nose || !l || !r) return { cx: null, cy: null, scale: null };
  return { cx: nose.x, cy: nose.y, scale: Math.hypot(l.x - r.x, l.y - r.y) };
}

function contiguousTail(samples, maxGap) {
  let start = 0;
  for (let i = 1; i < samples.length; i++) {
    if (samples[i].t - samples[i - 1].t > maxGap) start = i;
  }
  return start === 0 ? samples : samples.slice(start);
}

export function longestSegment(samples, maxGap) {
  const seconds = part => part.length ? part.at(-1).t - part[0].t : -1;
  let best = [];
  let cur = [];
  for (const s of samples) {
    if (cur.length && s.t - cur[cur.length - 1].t > maxGap) {
      if (seconds(cur) > seconds(best)) best = cur;
      cur = [];
    }
    cur.push(s);
  }
  return seconds(cur) > seconds(best) ? cur : best;
}

function analyze(samples, { minHz, maxHz, tracked }) {
  const duration = samples.length > 1 ? samples[samples.length - 1].t - samples[0].t : 0;
  const grid = resample(samples, FS);
  const bvp = bandpass(posSignal(grid.r, grid.g, grid.b, FS), FS, minHz, maxHz);
  const spec = spectrum(bvp, FS);
  const pick = selectPeak(spec, bandPeaks(spec, minHz, maxHz, 3), tracked, minHz, maxHz);
  const rawHr = pick ? pick.bpm : null;
  return {
    rawHr,
    sqi: pick ? snrSqi(spec, pick.freq, minHz) : 0,
    bvp,
    duration,
  };
}

function adequateSampling(samples, duration, minHz = 10) {
  return duration > 0 && (samples.length - 1) / duration >= minHz;
}

/**
 * Respiratory rate from modulation of pulse intervals (RSA).
 * A color oscillation that never moves the beat times does not produce a rate.
 */
function breathingRate(bvp, fs, hr, duration, { relax = false } = {}) {
  const minSec = relax ? 16 : RR_MIN_SEC;
  const minIbi = relax ? 14 : RR_MIN_IBI;
  const minSd = relax ? 0.008 : RR_MIN_IBI_SD;
  const minFrac = relax ? 0.32 : RR_MIN_PEAK_FRAC;
  if (duration < minSec || !(hr > 0)) return null;
  const run = longestIbiRun(bvp, fs, hr, relax ? { minPromFrac: 0.35 } : undefined);
  if (run.length < minIbi) return null;
  const span = run[run.length - 1].t - run[0].t;
  if (span < minSec - 4) return null;
  const sig = resampleSeries(
    run.map((p) => p.t),
    run.map((p) => p.ibi),
    RR_FS
  );
  if (sig.length < (relax ? 40 : 48)) return null;
  const mu = run.reduce((a, p) => a + p.ibi, 0) / run.length;
  let varSum = 0;
  for (const p of run) varSum += (p.ibi - mu) ** 2;
  const sd = Math.sqrt(varSum / run.length);
  if (sd < minSd) return null;
  const spec = spectrum(bandpass(center(sig), RR_FS, RR_LO, RR_HI), RR_FS);
  const peaks = bandPeaks(spec, RR_LO + RR_EDGE_HZ, RR_HI - RR_EDGE_HZ, 2);
  const peak = peaks[0];
  if (!peak || peak.bpm < RR_MIN_BPM || peak.bpm > RR_MAX_BPM) return null;
  if (peaks[1] && peaks[1].power > (relax ? 0.75 : 0.6) * peak.power) return null;
  const frac = peakFraction(spec, peak.freq, RR_LO, RR_HI, Math.max(0.05, 2 / span));
  if (frac < minFrac) return null;
  return peak.bpm;
}

/**
 * Prefer the pulse fundamental over its second harmonic, and don't let a
 * tracker that locked onto the harmonic veto that correction.
 */
function selectPeak(spec, cands, tracked, fMin, fMax) {
  const top = cands[0] ?? null;
  if (!top) return null;
  const fundamental = preferFundamental(spec, top, fMin, fMax);
  if (tracked == null || Math.abs(fundamental.bpm - tracked) <= MAX_JUMP_BPM) return fundamental;
  if (tracked >= 85 && Math.abs(fundamental.bpm - tracked / 2) <= 8) return fundamental;
  const near = cands.find((c) => Math.abs(c.bpm - tracked) <= 10);
  if (near && near.power >= 0.4 * top.power) return preferFundamental(spec, near, fMin, fMax);
  return null;
}

function preferFundamental(spec, pick, fMin, fMax) {
  if (!pick || pick.bpm < 85) return pick;
  const halfF = pick.freq / 2;
  if (halfF < fMin + 0.02 || halfF > fMax) return pick;
  const half = peakNear(spec, halfF, 0.1);
  // A real pulse often has a taller second harmonic. The lower peak is the
  // fundamental when it is a real peak and explains that harmonic (better SNR).
  if (!half || half.power < 0.2 * pick.power) return pick;
  if (snrSqi(spec, half.freq, fMin) + 0.05 < snrSqi(spec, pick.freq, fMin)) return pick;
  return half;
}

function peakNear({ power, df }, freq, tol) {
  const i0 = Math.max(1, Math.round((freq - tol) / df));
  const i1 = Math.min(power.length - 2, Math.round((freq + tol) / df));
  let best = -1;
  for (let i = i0; i <= i1; i++) {
    if (power[i] >= power[i - 1] && power[i] >= power[i + 1] && (best < 0 || power[i] > power[best])) {
      best = i;
    }
  }
  if (best < 0) return null;
  return refinePeak(power, df, best);
}

function motionScore(samples, nowSec) {
  const recent = samples.filter((s) => nowSec - s.t <= 1.5 && s.cx != null);
  if (recent.length < 5) return 0;
  const scale = median(recent.map((s) => s.scale)) || 1;
  const mx = median(recent.map((s) => s.cx));
  const my = median(recent.map((s) => s.cy));
  let worst = 0;
  for (const s of recent) worst = Math.max(worst, Math.hypot(s.cx - mx, s.cy - my));
  return worst / scale;
}

function resample(samples, fs) {
  const t0 = samples[0].t;
  const t1 = samples[samples.length - 1].t;
  const n = Math.floor((t1 - t0) * fs) + 1;
  const r = new Float64Array(n);
  const g = new Float64Array(n);
  const b = new Float64Array(n);
  let j = 0;
  for (let i = 0; i < n; i++) {
    const t = t0 + i / fs;
    while (j < samples.length - 2 && samples[j + 1].t < t) j++;
    const a = samples[j];
    const c = samples[j + 1] ?? a;
    const span = c.t - a.t;
    const w = span > 0 ? Math.min(1, Math.max(0, (t - a.t) / span)) : 0;
    r[i] = a.r + w * (c.r - a.r);
    g[i] = a.g + w * (c.g - a.g);
    b[i] = a.b + w * (c.b - a.b);
  }
  return { r, g, b };
}

/** Windowed POS (Wang et al. 2017) with overlap-add. */
function posSignal(r, g, b, fs) {
  const n = r.length;
  const l = Math.max(2, Math.round(1.6 * fs));
  const out = new Float64Array(n);
  const s1 = new Float64Array(l);
  const s2 = new Float64Array(l);
  for (let start = 0; start + l <= n; start++) {
    const mr = meanRange(r, start, l);
    const mg = meanRange(g, start, l);
    const mb = meanRange(b, start, l);
    if (!mr || !mg || !mb) continue;
    for (let k = 0; k < l; k++) {
      const rn = r[start + k] / mr;
      const gn = g[start + k] / mg;
      const bn = b[start + k] / mb;
      s1[k] = gn - bn;
      s2[k] = gn + bn - 2 * rn;
    }
    const alpha = std(s1) / (std(s2) || 1);
    let m = 0;
    for (let k = 0; k < l; k++) m += s1[k] + alpha * s2[k];
    m /= l;
    for (let k = 0; k < l; k++) out[start + k] += s1[k] + alpha * s2[k] - m;
  }
  return out;
}

function meanRange(arr, start, len) {
  let s = 0;
  for (let k = 0; k < len; k++) s += arr[start + k];
  return s / len;
}

function biquad(type, fc, fs) {
  const w0 = (2 * Math.PI * fc) / fs;
  const cos = Math.cos(w0);
  const alpha = Math.sin(w0) / (2 * Math.SQRT1_2);
  const a0 = 1 + alpha;
  const b0 = type === "lp" ? (1 - cos) / 2 : (1 + cos) / 2;
  const b1 = type === "lp" ? 1 - cos : -(1 + cos);
  return [b0 / a0, b1 / a0, b0 / a0, (-2 * cos) / a0, (1 - alpha) / a0];
}

function applyBiquad(x, [b0, b1, b2, a1, a2]) {
  const y = new Float64Array(x.length);
  let x1 = 0;
  let x2 = 0;
  let y1 = 0;
  let y2 = 0;
  for (let i = 0; i < x.length; i++) {
    const v = b0 * x[i] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1;
    x1 = x[i];
    y2 = y1;
    y1 = v;
    y[i] = v;
  }
  return y;
}

/** Zero-phase Butterworth band-pass (HP + LP biquads, forward-backward, reflect padding). */
function bandpass(x, fs, f1, f2) {
  const n = x.length;
  const pad = Math.min(n - 1, Math.round(2 * fs));
  const padded = new Float64Array(n + 2 * pad);
  for (let i = 0; i < pad; i++) padded[i] = 2 * x[0] - x[pad - i];
  padded.set(x, pad);
  for (let i = 0; i < pad; i++) padded[pad + n + i] = 2 * x[n - 1] - x[n - 2 - i];
  const hp = biquad("hp", f1, fs);
  const lp = biquad("lp", f2, fs);
  let y = applyBiquad(applyBiquad(padded, hp), lp);
  y.reverse();
  y = applyBiquad(applyBiquad(y, hp), lp);
  y.reverse();
  return y.slice(pad, pad + n);
}

function spectrum(signal, fs, minFft = 4096) {
  const n = Math.max(nextPow2(signal.length), minFft);
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  const win = hann(signal.length);
  for (let i = 0; i < signal.length; i++) re[i] = signal[i] * win[i];
  fft(re, im);
  const power = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) power[i] = re[i] * re[i] + im[i] * im[i];
  return { power, df: fs / n };
}

function bandPeaks({ power, df }, fMin, fMax, k) {
  const i0 = Math.max(1, Math.ceil(fMin / df));
  const i1 = Math.min(power.length - 2, Math.floor(fMax / df));
  const peaks = [];
  for (let i = i0; i <= i1; i++) {
    if (power[i] >= power[i - 1] && power[i] >= power[i + 1]) peaks.push(i);
  }
  peaks.sort((a, b) => power[b] - power[a]);
  return peaks.slice(0, k).map((i) => refinePeak(power, df, i));
}

function refinePeak(power, df, i) {
  const a = power[i - 1];
  const b = power[i];
  const c = power[i + 1];
  const denom = a - 2 * b + c;
  const delta = denom ? Math.max(-0.5, Math.min(0.5, (0.5 * (a - c)) / denom)) : 0;
  const freq = (i + delta) * df;
  return { freq, bpm: freq * 60, power: b };
}

/** SNR around fundamental + first harmonic (de Haan & Jeanne), mapped to 0..1. */
function snrSqi({ power, df }, f0, fMin) {
  const fMax = Math.min(4, (power.length - 1) * df);
  let sig = 0;
  let noise = 0;
  for (let i = Math.ceil(fMin / df); i * df <= fMax; i++) {
    const f = i * df;
    if (Math.abs(f - f0) <= 0.1 || Math.abs(f - 2 * f0) <= 0.2) sig += power[i];
    else noise += power[i];
  }
  if (sig <= 0 || noise <= 0) return 0;
  const snrDb = 10 * Math.log10(sig / noise);
  return Math.min(1, Math.max(0, (snrDb + 5) / 15));
}

function center(x) {
  const m = mean(x);
  const y = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) y[i] = x[i] - m;
  return y;
}

function resampleSeries(times, values, fs) {
  const t0 = times[0];
  const t1 = times[times.length - 1];
  const n = Math.floor((t1 - t0) * fs) + 1;
  const out = new Float64Array(n);
  let j = 0;
  for (let i = 0; i < n; i++) {
    const t = t0 + i / fs;
    while (j < times.length - 2 && times[j + 1] < t) j++;
    const span = times[j + 1] - times[j];
    const w = span > 0 ? Math.min(1, Math.max(0, (t - times[j]) / span)) : 0;
    out[i] = values[j] + w * (values[j + 1] - values[j]);
  }
  return out;
}

/** Share of respiratory-band power sitting in the main lobe around `freq`. */
function peakFraction({ power, df }, freq, fLo, fHi, halfWidth) {
  let peakP = 0;
  let bandP = 0;
  for (let i = 1; i < power.length; i++) {
    const f = i * df;
    if (f < fLo || f > fHi) continue;
    bandP += power[i];
    if (Math.abs(f - freq) <= halfWidth) peakP += power[i];
  }
  return bandP > 0 ? peakP / bandP : 0;
}

function pulsePeaks(bvp, fs, hr, { minPromFrac = 0 } = {}) {
  const period = 60 / hr;
  const minDist = Math.max(1, Math.floor(0.6 * period * fs));
  const peaks = [];
  for (let i = 1; i < bvp.length - 1; i++) {
    if (bvp[i] <= 0 || bvp[i] < bvp[i - 1] || bvp[i] < bvp[i + 1]) continue;
    if (!peaks.length || i - peaks[peaks.length - 1] >= minDist) peaks.push(i);
    else if (bvp[i] > bvp[peaks[peaks.length - 1]]) peaks[peaks.length - 1] = i;
  }
  const kept = minPromFrac > 0 ? prominentPeaks(bvp, peaks, minPromFrac) : peaks;
  const periodS = period;
  const points = [];
  for (let i = 1; i < kept.length; i++) {
    const t0 = minPromFrac > 0 ? peakTime(bvp, kept[i - 1], fs) : kept[i - 1] / fs;
    const t1 = minPromFrac > 0 ? peakTime(bvp, kept[i], fs) : kept[i] / fs;
    const dt = t1 - t0;
    if (dt > 0.7 * periodS && dt < 1.3 * periodS) points.push({ t: t1, ibi: dt });
  }
  return points;
}

/** Drop local maxima that are only a small bump next to a real pulse. */
function prominentPeaks(bvp, peaks, minPromFrac) {
  const scored = peaks.map((i) => ({ i, prom: prominence(bvp, i) }));
  const vals = scored
    .map((s) => s.prom)
    .filter((v) => v > 0)
    .sort((a, b) => a - b);
  if (!vals.length) return [];
  const typical = vals[Math.floor((vals.length - 1) * 0.75)];
  if (!(typical > 0)) return [];
  return scored.filter((s) => s.prom >= minPromFrac * typical).map((s) => s.i);
}

function prominence(bvp, i) {
  const lo = Math.max(0, i - 40);
  const hi = Math.min(bvp.length - 1, i + 40);
  let left = bvp[i];
  let right = bvp[i];
  for (let k = lo; k < i; k++) left = Math.min(left, bvp[k]);
  for (let k = i + 1; k <= hi; k++) right = Math.min(right, bvp[k]);
  return bvp[i] - Math.max(left, right);
}

function peakTime(bvp, i, fs) {
  const a = bvp[i - 1] ?? bvp[i];
  const b = bvp[i];
  const c = bvp[i + 1] ?? bvp[i];
  const denom = a - 2 * b + c;
  const delta = denom ? Math.max(-0.5, Math.min(0.5, (0.5 * (a - c)) / denom)) : 0;
  return (i + delta) / fs;
}

function longestIbiRun(bvp, fs, hr, opts) {
  const points = pulsePeaks(bvp, fs, hr, opts);
  const period = 60 / hr;
  let best = [];
  let cur = [];
  for (const p of points) {
    if (cur.length && p.t - cur[cur.length - 1].t > 1.6 * period) {
      if (cur.length > best.length) best = cur;
      cur = [];
    }
    cur.push(p);
  }
  return cur.length > best.length ? cur : best;
}

/**
 * Camera RMSSD on one clean stretch. The level is relative to a one-frame
 * timing error (~33 ms at 30 fps), which lands in successive interval
 * differences and makes the millisecond value larger than ECG or a wristband.
 * Callers show the level, not the milliseconds.
 */
export function assessVariability(bvp, fs, hr, duration, { relax = false } = {}) {
  const minSec = relax ? 22 : RMSSD_MIN_SEC;
  const minIbi = relax ? 12 : RMSSD_MIN_IBI;
  const coverage = relax ? 0.55 : RMSSD_MIN_COVERAGE;
  const spanFrac = relax ? 0.7 : 0.85;
  if (duration < minSec || !(hr > 0) || !(fs > 0)) return null;
  const run = longestIbiRun(bvp, fs, hr, {
    minPromFrac: relax ? 0.35 : PEAK_PROM_FRAC,
  });
  if (run.length < minIbi) return null;
  const span = run[run.length - 1].t - run[0].t;
  if (span < duration * spanFrac) return null;
  const expected = (duration * hr) / 60;
  if (run.length < coverage * expected) return null;
  let acc = 0;
  for (let i = 1; i < run.length; i++) acc += (run[i].ibi - run[i - 1].ibi) ** 2;
  const rmssdMs = Math.sqrt(acc / (run.length - 1)) * 1000;
  return { level: variabilityLevel(rmssdMs, 1000 / fs), rmssdMs };
}

/** low: within about one frame of peak error. high: well above that. Not a wristband scale. */
export function variabilityLevel(rmssdMs, frameMs = 1000 / 30) {
  if (!(rmssdMs >= 0) || !(frameMs > 0)) return null;
  const frameNoise = frameMs * 2;
  if (rmssdMs < frameNoise) return "low";
  if (rmssdMs < frameNoise * 2) return "moderate";
  return "high";
}

export function median(arr) {
  if (!arr.length) return null;
  const s = [...arr].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function mean(arr) {
  if (!arr.length) return 0;
  let s = 0;
  for (const v of arr) s += v;
  return s / arr.length;
}

function std(arr) {
  if (arr.length < 2) return 0;
  const m = mean(arr);
  let s = 0;
  for (const v of arr) s += (v - m) ** 2;
  return Math.sqrt(s / (arr.length - 1));
}

function hann(n) {
  const w = new Float64Array(n);
  for (let i = 0; i < n; i++) w[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (n - 1 || 1)));
  return w;
}

function nextPow2(n) {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let j = 0; j < len / 2; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + len / 2] * wRe - im[i + j + len / 2] * wIm;
        const vIm = re[i + j + len / 2] * wIm + im[i + j + len / 2] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + len / 2] = uRe - vRe;
        im[i + j + len / 2] = uIm - vIm;
        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }
}
