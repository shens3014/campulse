/** Synthetic checks for the webcam RMSSD / stress / blink changes. */
import { assessVariability, longestSegment, RppgEngine, variabilityLevel } from "./src/rppg.js";
import { BlinkTracker } from "./src/blink.js";
import { dominantLabel, fatigueLabel, stressLabel } from "./src/physio.js";
import { loadAwakeRest, saveAwakeRest } from "./src/baseline.js";

const FS = 30;
let failed = 0;

function check(name, cond, extra) {
  if (cond) {
    console.log(`ok  ${name}`);
    return;
  }
  failed += 1;
  console.error(`FAIL ${name}`, extra ?? "");
}

function addGauss(y, fs, center, amp, sigma) {
  const i0 = Math.max(0, Math.floor((center - 4 * sigma) * fs));
  const i1 = Math.min(y.length - 1, Math.ceil((center + 4 * sigma) * fs));
  for (let i = i0; i <= i1; i++) {
    const x = i / fs - center;
    y[i] += amp * Math.exp(-0.5 * (x / sigma) ** 2);
  }
}

function pulseTrain(seconds, hr, { delta = 0, echo = 0, echoAt = 0.7, dropEvery = 0 } = {}) {
  const y = new Float64Array(Math.round(seconds * FS));
  const mean = 60 / hr;
  let t = 0.35;
  let k = 0;
  while (t < seconds - 0.35) {
    if (!dropEvery || k % dropEvery !== 0) {
      addGauss(y, FS, t, 1, 0.07);
      if (echo) addGauss(y, FS, t + echoAt * mean, echo, 0.04);
    }
    const sign = k % 2 === 0 ? 1 : -1;
    t += mean + sign * delta;
    k += 1;
  }
  return y;
}

check("12s window is not an RMSSD", assessVariability(pulseTrain(12, 72), FS, 72, 12) == null);
const steady = assessVariability(pulseTrain(36, 72, { delta: 0.008 }), FS, 72, 36);
check("small jitter stays in the low camera band", steady?.level === "low", steady);
const wide = assessVariability(pulseTrain(36, 72, { delta: 0.08 }), FS, 72, 36);
check("large jitter is the high band", wide?.level === "high", wide);
const bumpy = assessVariability(pulseTrain(36, 72, { delta: 0.008, echo: 0.3, echoAt: 0.7 }), FS, 72, 36);
check("a weak extra bump is not a second heartbeat", bumpy?.level === "low", bumpy);
const skipped = assessVariability(pulseTrain(36, 72, { dropEvery: 2 }), FS, 72, 36);
check("dropping every other beat yields no level", skipped == null, skipped);
check("level bands sit on the frame error, not wristband ms", variabilityLevel(40) === "low" && variabilityLevel(90) === "moderate" && variabilityLevel(180) === "high");

function skin(t, hr, breathHz) {
  const pulse = Math.sin((2 * Math.PI * hr * t) / 60);
  const breath = breathHz ? 0.35 * Math.sin(2 * Math.PI * breathHz * t) : 0;
  const p = pulse * (1 + breath);
  return { r: 188 + 1.4 * p, g: 118 - 2.6 * p, b: 136 + 0.35 * p };
}

function feed(engine, seconds, hr, breathHz) {
  for (let i = 0; i <= seconds * FS; i++) {
    const t = i / FS;
    engine.appendSample(t, skin(t, hr, breathHz), { cx: 0.5, cy: 0.5, scale: 0.4 });
  }
}

const short = new RppgEngine();
feed(short, 12, 72, 0);
const early = short.estimate(12);
check("12s engine does not publish RMSSD", early.hrvLevel == null && !("rmssd" in early), early);

const full = new RppgEngine();
feed(full, 42, 72, 0.25);
const reading = full.sessionReading();
check("40s clean pulse has a relative level and a heart rate", reading?.hrvLevel != null && Math.abs(reading.hr - 72) < 2, reading);
check("session result has no millisecond RMSSD", reading != null && !("rmssd" in reading));

function landmarks(ear) {
  const lm = [];
  for (const idx of [
    [33, 160, 158, 133, 153, 144],
    [362, 385, 387, 263, 373, 380],
  ]) {
    const [i1, i2, i3, i4, i5, i6] = idx;
    lm[i1] = { x: 0, y: 0 };
    lm[i4] = { x: 1, y: 0 };
    lm[i2] = { x: 0.3, y: ear };
    lm[i6] = { x: 0.3, y: 0 };
    lm[i3] = { x: 0.7, y: ear };
    lm[i5] = { x: 0.7, y: 0 };
  }
  return lm;
}

const blink = new BlinkTracker();
let included = 0;
let closedLike = 0;
for (let i = 0; i < 30 * FS; i++) {
  const t = i / FS;
  const inBlink = t % 3 < 0.15 && t > 0.4;
  const ear = inBlink ? 0.05 : 0.32;
  blink.update(landmarks(ear), t);
  if (i > 5 * FS) {
    included += 1;
    if (ear < 0.32 * 0.75) closedLike += 1;
  }
}
const blinkOnly = blink.perclos;
check("blink rate counts the blinks", blink.rate != null && blink.rate >= 15 && blink.rate <= 25, blink.rate);
check("blink frames are not eye-closure time", blinkOnly != null && blinkOnly < 0.02, { blinkOnly, naive: closedLike / included });

for (let i = 0; i < 3 * FS; i++) blink.update(landmarks(0.04), 30 + i / FS);
check("a long closure still raises eye-closure", blink.perclos > 0.05, blink.perclos);

check(
  "no awake baseline uses provisional fatigue",
  fatigueLabel({ blinkRate: 6, perclos: 0.2 }).provisional === true &&
    fatigueLabel({ blinkRate: 6, perclos: 0.2 }).level !== "warming_up"
);
check(
  "own awake rate is the fatigue reference",
  fatigueLabel({ blinkRate: 17, perclos: 0.02, awake: { blinkRate: 18, perclos: 0.01 } }).level === "alert" &&
    fatigueLabel({ blinkRate: 6, perclos: 0.02, awake: { blinkRate: 18, perclos: 0.01 } }).level === "high" &&
    fatigueLabel({ blinkRate: 17, perclos: 0.02, awake: { blinkRate: 18, perclos: 0.01 } }).provisional !== true
);
check(
  "no rest control uses provisional stress",
  stressLabel({ hr: 72, hrvLevel: "moderate", sqi: 0.8, rest: null }).provisional === true &&
    stressLabel({ hr: 72, hrvLevel: "moderate", sqi: 0.8, rest: null }).level !== "warming_up"
);
check(
  "matching the saved rest stays low",
  stressLabel({ hr: 71, hrvLevel: "moderate", sqi: 0.8, rest: { hr: 70, hrvLevel: "moderate" } }).level === "low"
);
check(
  "heart rate above the saved rest stays high",
  stressLabel({ hr: 88, hrvLevel: "moderate", sqi: 0.8, rest: { hr: 70, hrvLevel: "moderate" } }).level === "high"
);

const counts = new Map([
  ["中性", 40],
  ["偏积极", 4],
  ["偏紧绷", 3],
]);
check("expression is the common label, not a blend", dominantLabel(counts) === "中性");

const store = {
  mem: new Map(),
  getItem(k) {
    return this.mem.has(k) ? this.mem.get(k) : null;
  },
  setItem(k, v) {
    this.mem.set(k, v);
  },
};
const saved = saveAwakeRest({ hr: 68, hrvLevel: "low", blinkRate: 16, perclos: 0.01 }, store);
const loaded = loadAwakeRest(store);
check("awake rest round-trips in local storage", saved?.hr === 68 && loaded?.blinkRate === 16 && loaded?.hrvLevel === "low");
const kept = saveAwakeRest({ hr: null, blinkRate: 14, perclos: 0.02 }, store);
check("a blink-only save keeps the previous heart rate", kept?.hr === 68 && kept?.blinkRate === 15, kept);

const blockedWrite = {
  getItem: () => null,
  setItem() { throw new Error("storage quota exceeded"); },
};
check("a failed write reports an unsaved baseline", saveAwakeRest({ hr: 68 }, blockedWrite) === null);
const originalStorage = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
try {
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    get() { throw new Error("storage access denied"); },
  });
  check("a blocked storage getter allows startup", loadAwakeRest() === null);
  check("a blocked storage getter allows measurement without saving", saveAwakeRest({ hr: 68 }) === null);
} finally {
  if (originalStorage) Object.defineProperty(globalThis, "localStorage", originalStorage);
  else delete globalThis.localStorage;
}

const gapEye = new BlinkTracker();
for (let i=0;i<60;i++) gapEye.update(landmarks(0.3), i/30);
check("returning from a long absence rewarms eye rate", gapEye.update(landmarks(0.3),25).rate === null);

const mixed = [...Array.from({length:120}, (_,i)=>({t:i/30})),
  ...Array.from({length:90}, (_,i)=>({t:10+i/15}))];
check("variable fps segments are selected by elapsed time",longestSegment(mixed,0.5)[0].t === 10);

function region(t, hr) {
  return { ...skin(t,hr,0), luma:125, skinFraction:0.8 };
}
const adaptive = new RppgEngine({adaptiveRegions:true});
const reject = new RppgEngine({adaptiveRegions:true});
for (let i=0; i<=15*20; i++) {
  const t=i/15;
  const regions={forehead:region(t,72),cheekL:region(t,73),cheekR:region(t,101)};
  adaptive.appendSample(t,{...regions.forehead,regions});
  reject.appendSample(t,{...regions.forehead,regions:{...regions,cheekL:region(t,90),cheekR:region(t,114)}});
}
check("two agreeing regions recover pulse",Math.abs((adaptive.sessionReading()?.hr ?? 0)-72.5)<2);
check("inconsistent regions abstain",reject.sessionReading() === null);

function breathingAt(fps,seconds,skip=false) {
  const engine = new RppgEngine();
  for(let i=0;i<=fps*seconds;i++) {
    if (skip && (i*41)%17 < 3) continue;
    const t=i/fps;
    const phaseTime=t+0.065*Math.sin(2*Math.PI*0.25*t);
    engine.appendSample(t,skin(phaseTime,72,0));
  }
  return engine.estimate(seconds);
}
const dropped = breathingAt(30,36,true);
check("irregularly dropped frames preserve the respiratory peak",dropped.rr != null && Math.abs(dropped.rr-15)<2,dropped);
const slower=breathingAt(15,36);
check("15 fps supports interval-derived respiration",slower.rr != null && Math.abs(slower.rr-15)<2, slower);
check("sparse sampling withholds variability and respiration",breathingAt(5,36).hrvLevel === null && breathingAt(5,36).rr === null);

function countPulseWindows(gap) {
  const engine = new RppgEngine();
  for (let i = 0; i <= 56 * FS; i++) {
    const t = i / FS;
    if (gap && t >= 33 && t < 34) continue;
    engine.appendSample(t, skin(t, 72, 0.25));
  }
  const analyze = engine.pulseEstimate.bind(engine);
  const windows = [];
  engine.pulseEstimate = (samples, options) => {
    windows.push(samples[0].t);
    return analyze(samples, options);
  };
  engine.estimate(56);
  return windows;
}

const shared = countPulseWindows(false);
check("RR and variability share analysis for an identical stable window", shared.length === 2, shared);
const separate = countPulseWindows(true);
check("RR and variability analyze different stable windows after a gap",
  separate.length === 3 && separate[1] === 34 && separate[2] === 0, separate);

if (failed) {
  console.error(`${failed} failed`);
  process.exit(1);
}
console.log("all checks passed");
