import { median } from "./rppg.js";

const BASE = "campulse.awakeRest.v2";
const HISTORY = "campulse.history.v1";
const LEGACY = "campulse.awakeRest.v1";
const LEVELS = ["low", "moderate", "high"];

function read(key, storage) {
  if (storage === undefined) storage = globalThis.localStorage;
  return JSON.parse(storage?.getItem(key) ?? "null");
}

function finite(value, lo, hi) {
  return Number.isFinite(value) && value >= lo && value <= hi ? value : null;
}

function snapshot(data) {
  if (!data || typeof data !== "object") return null;
  return {
    savedAt: typeof data.savedAt === "string" ? data.savedAt : null,
    hr: finite(data.hr, 35, 220),
    blinkRate: finite(data.blinkRate, 0, 80),
    perclos: finite(data.perclos, 0, 1),
    hrvLevel: LEVELS.includes(data.hrvLevel) ? data.hrvLevel : null,
  };
}

function baseRows(storage) {
  const rows = read(BASE, storage);
  return (Array.isArray(rows) ? rows : [read(LEGACY, storage)])
    .slice(-30).map(snapshot).filter(row => row && (row.hr != null || row.blinkRate != null));
}

function aggregate(rows) {
  if (!rows.length) return null;
  const pulse = rows.filter(r => r.hr != null), eyes = rows.filter(r => r.blinkRate != null);
  const hrs = pulse.map(r => r.hr).sort((a,b) => a-b);
  const blinks = eyes.map(r => r.blinkRate).sort((a,b) => a-b);
  const hrv = median(pulse.map(r => LEVELS.indexOf(r.hrvLevel)).filter(index => index >= 0));
  const range = a => a.length ? [a[Math.floor((a.length-1)*0.25)], a[Math.ceil((a.length-1)*0.75)]] : null;
  return { hr: median(hrs), blinkRate: median(blinks), perclos: median(eyes.map(r => r.perclos).filter(Number.isFinite)),
    hrvLevel: hrv == null ? null : LEVELS[Math.round(hrv)], savedAt: rows.at(-1).savedAt,
    hrCount: hrs.length, eyeCount: eyes.length, hrRange: range(hrs), eyeRange: range(blinks) };
}

export function loadAwakeRest(storage) {
  try { return aggregate(baseRows(storage)); } catch { return null; }
}

export function saveAwakeRest(data, storage) {
  try {
    if (storage === undefined) storage = globalThis.localStorage;
    const row = snapshot(data);
    if (!row || !storage || (row.hr == null && row.blinkRate == null)) return null;
    row.savedAt = new Date().toISOString();
    const rows = [...baseRows(storage), row].slice(-30);
    storage.setItem(BASE, JSON.stringify(rows));
    return aggregate(rows);
  } catch { return null; }
}

export function loadHistory(storage) {
  try {
    const rows = read(HISTORY, storage);
    return Array.isArray(rows) ? rows.filter(r => r && typeof r.savedAt === "string").slice(-30) : [];
  } catch { return []; }
}

export function saveHistory(data, storage) {
  try {
    if (storage === undefined) storage = globalThis.localStorage;
    if (!storage) return false;
    const row = { ...snapshot(data), savedAt: new Date().toISOString(),
      seconds: data.seconds, usable: data.usable, adaptive: data.adaptive === true };
    storage.setItem(HISTORY, JSON.stringify([...loadHistory(storage), row].slice(-30)));
    return true;
  } catch { return false; }
}
