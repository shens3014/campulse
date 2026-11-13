/** POS rPPG + spectral HR / SQI / RR / peak IBIs. Browser research prototype. */

const CHEEK_L = [50, 101, 118, 202, 187, 205];
const CHEEK_R = [280, 330, 347, 422, 411, 425];
const FOREHEAD = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288];

export class RppgEngine {
  constructor({ windowSec = 12, minHz = 0.75, maxHz = 3.0 } = {}) {
    this.windowSec = windowSec;
    this.minHz = minHz;
    this.maxHz = maxHz;
    this.samples = []; // { t, r, g, b }
    this.lastHr = null;
    this.lastSqi = null;
    this.lastRr = null;
    this.lastRmssd = null;
    this.hrHistory = []; // { t, hr }
  }

  reset() {
    this.samples = [];
    this.lastHr = null;
    this.lastSqi = null;
    this.lastRr = null;
    this.lastRmssd = null;
    this.hrHistory = [];
  }

  pushFrame(landmarks, imageData, width, height, tSec) {
    const rgb = meanRoiRgb(landmarks, imageData, width, height, [
      ...CHEEK_L,
      ...CHEEK_R,
      ...FOREHEAD,
    ]);
    if (!rgb) return null;
    this.samples.push({ t: tSec, ...rgb });
    const cutoff = tSec - this.windowSec;
    while (this.samples.length && this.samples[0].t < cutoff) {
      this.samples.shift();
    }
    return rgb;
  }

  estimate(nowSec) {
    if (this.samples.length < 64) {
      return {
        hr: null,
        sqi: null,
        rr: null,
        rmssd: null,
        warming: true,
        progress: this.samples.length / 64,
      };
    }

    const ts = this.samples.map((s) => s.t);
    const duration = ts[ts.length - 1] - ts[0];
    if (duration < 6) {
      return {
        hr: null,
        sqi: null,
        rr: null,
        rmssd: null,
        warming: true,
        progress: duration / 8,
      };
    }

    const fs = (this.samples.length - 1) / duration;
    const r = this.samples.map((s) => s.r);
    const g = this.samples.map((s) => s.g);
    const b = this.samples.map((s) => s.b);
    const pos = posSignal(r, g, b);
    const filtered = bandpass(pos, fs, this.minHz, this.maxHz);

    const hrBand = spectralPeak(filtered, fs, this.minHz, this.maxHz);
    const rrBand = spectralPeak(filtered, fs, 0.1, 0.5);
    const peaks = findPeaks(filtered, fs);
    const ibis = [];
    for (let i = 1; i < peaks.length; i++) {
      const dt = (peaks[i] - peaks[i - 1]) / fs;
      if (dt > 0.35 && dt < 1.5) ibis.push(dt);
    }
    const rmssd = computeRmssd(ibis);

    this.lastHr = hrBand.bpm;
    this.lastSqi = hrBand.sqi;
    this.lastRr = rrBand.bpm > 4 && rrBand.bpm < 35 ? rrBand.bpm : null;
    this.lastRmssd = rmssd;

    if (this.lastHr != null && (this.hrHistory.length === 0 || nowSec - this.hrHistory.at(-1).t >= 0.8)) {
      this.hrHistory.push({ t: nowSec, hr: this.lastHr });
      const keep = nowSec - 60;
      while (this.hrHistory.length && this.hrHistory[0].t < keep) this.hrHistory.shift();
    }

    return {
      hr: this.lastHr,
      sqi: this.lastSqi,
      rr: this.lastRr,
      rmssd: this.lastRmssd,
      warming: false,
      progress: 1,
      signal: filtered,
      fs,
    };
  }
}

function meanRoiRgb(landmarks, imageData, width, height, indices) {
  const data = imageData.data;
  let r = 0;
  let g = 0;
  let b = 0;
  let n = 0;
  for (const idx of indices) {
    const lm = landmarks[idx];
    if (!lm) continue;
    const x = Math.round(lm.x * width);
    const y = Math.round(lm.y * height);
    for (let dy = -2; dy <= 2; dy++) {
      for (let dx = -2; dx <= 2; dx++) {
        const xx = x + dx;
        const yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= width || yy >= height) continue;
        const i = (yy * width + xx) * 4;
        r += data[i];
        g += data[i + 1];
        b += data[i + 2];
        n++;
      }
    }
  }
  if (n < 20) return null;
  return { r: r / n, g: g / n, b: b / n };
}

function posSignal(r, g, b) {
  const n = r.length;
  const rn = detrend(normalize(r));
  const gn = detrend(normalize(g));
  const bn = detrend(normalize(b));
  const s1 = new Float64Array(n);
  const s2 = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    s1[i] = gn[i] - bn[i];
    s2[i] = -2 * rn[i] + gn[i] + bn[i];
  }
  const std1 = std(s1) || 1;
  const std2 = std(s2) || 1;
  const alpha = std1 / std2;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = s1[i] + alpha * s2[i];
  return out;
}

function normalize(arr) {
  const m = mean(arr) || 1;
  return arr.map((v) => v / m);
}

function detrend(arr) {
  const n = arr.length;
  if (n < 2) return Float64Array.from(arr);
  const xMean = (n - 1) / 2;
  let yMean = 0;
  for (const v of arr) yMean += v;
  yMean /= n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const dx = i - xMean;
    num += dx * (arr[i] - yMean);
    den += dx * dx;
  }
  const slope = den ? num / den : 0;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = arr[i] - (yMean + slope * (i - xMean));
  return out;
}

function bandpass(signal, fs, f1, f2) {
  // Cascaded one-pole high/low as lightweight bandpass.
  const hp = onePoleHighpass(signal, fs, f1);
  return onePoleLowpass(hp, fs, f2);
}

function onePoleHighpass(x, fs, fc) {
  const rc = 1 / (2 * Math.PI * fc);
  const dt = 1 / fs;
  const a = rc / (rc + dt);
  const y = new Float64Array(x.length);
  y[0] = x[0];
  for (let i = 1; i < x.length; i++) {
    y[i] = a * (y[i - 1] + x[i] - x[i - 1]);
  }
  return y;
}

function onePoleLowpass(x, fs, fc) {
  const rc = 1 / (2 * Math.PI * fc);
  const dt = 1 / fs;
  const a = dt / (rc + dt);
  const y = new Float64Array(x.length);
  y[0] = x[0];
  for (let i = 1; i < x.length; i++) {
    y[i] = y[i - 1] + a * (x[i] - y[i - 1]);
  }
  return y;
}

function spectralPeak(signal, fs, fMin, fMax) {
  const n = nextPow2(signal.length);
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  const win = hann(signal.length);
  for (let i = 0; i < signal.length; i++) {
    re[i] = signal[i] * win[i];
  }
  fft(re, im);
  const i0 = Math.max(1, Math.floor((fMin * n) / fs));
  const i1 = Math.min(n / 2 - 1, Math.ceil((fMax * n) / fs));
  let bestI = i0;
  let bestP = 0;
  let total = 0;
  for (let i = i0; i <= i1; i++) {
    const p = re[i] * re[i] + im[i] * im[i];
    total += p;
    if (p > bestP) {
      bestP = p;
      bestI = i;
    }
  }
  const freq = (bestI * fs) / n;
  const sqi = total > 0 ? Math.min(1, bestP / (total / Math.max(1, i1 - i0 + 1)) / 8) : 0;
  return { bpm: freq * 60, sqi, freq };
}

function findPeaks(signal, fs) {
  const minDist = Math.max(1, Math.floor(0.35 * fs));
  const thr = mean(signal) + 0.4 * std(signal);
  const peaks = [];
  for (let i = 1; i < signal.length - 1; i++) {
    if (signal[i] > thr && signal[i] >= signal[i - 1] && signal[i] >= signal[i + 1]) {
      if (!peaks.length || i - peaks[peaks.length - 1] >= minDist) peaks.push(i);
      else if (signal[i] > signal[peaks[peaks.length - 1]]) peaks[peaks.length - 1] = i;
    }
  }
  return peaks;
}

function computeRmssd(ibis) {
  if (ibis.length < 3) return null;
  let acc = 0;
  let n = 0;
  for (let i = 1; i < ibis.length; i++) {
    const d = (ibis[i] - ibis[i - 1]) * 1000;
    acc += d * d;
    n++;
  }
  return n ? Math.sqrt(acc / n) : null;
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
