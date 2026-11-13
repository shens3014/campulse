/** Lightweight stress / fatigue / affect labels inspired by fusion + affect modules. */

export function stressLabel({ hr, rmssd, sqi, baseline }) {
  if (hr == null || sqi == null || sqi < 0.25) {
    return { level: "warming_up", detail: "等待稳定信号" };
  }
  const hr0 = baseline.hr ?? hr;
  const rmssd0 = baseline.rmssd ?? rmssd ?? 40;
  const hrZ = (hr - hr0) / Math.max(6, hr0 * 0.08);
  const hrvZ = rmssd != null ? (rmssd0 - rmssd) / Math.max(8, rmssd0 * 0.25) : 0;
  const score = 0.55 * hrZ + 0.45 * hrvZ;

  if (score < -0.4) return { level: "low", detail: "相对放松", score };
  if (score < 0.55) return { level: "moderate", detail: "适中负荷", score };
  if (score < 1.2) return { level: "elevated", detail: "偏高 · 注意休息", score };
  return { level: "high", detail: "明显升高 · 非诊断", score };
}

export function fatigueLabel({ blinkRate, perclos }) {
  if (blinkRate == null && perclos == null) {
    return { level: "warming_up", detail: "采集眨眼中" };
  }
  const rate = blinkRate ?? 12;
  const pc = perclos ?? 0.08;
  // Very low blink can also indicate staring fatigue; high PERCLOS → drowsy.
  let score = 0;
  if (pc > 0.12) score += (pc - 0.12) * 8;
  if (rate < 8) score += (8 - rate) * 0.08;
  if (rate > 28) score += (rate - 28) * 0.05;

  if (score < 0.25) return { level: "alert", detail: "较清醒", score };
  if (score < 0.7) return { level: "mild", detail: "轻度疲劳迹象", score };
  if (score < 1.3) return { level: "marked", detail: "疲劳迹象增强", score };
  return { level: "high", detail: "建议休息", score };
}

export function affectFromBlendshapes(categories) {
  if (!categories?.length) return { label: "—", detail: "无表情数据" };
  const map = Object.fromEntries(categories.map((c) => [c.categoryName, c.score]));
  const smile = avg(map.mouthSmileLeft, map.mouthSmileRight);
  const frown = avg(map.mouthFrownLeft, map.mouthFrownRight);
  const browDown = avg(map.browDownLeft, map.browDownRight);
  const browUp = map.browInnerUp ?? 0;
  const jaw = map.jawOpen ?? 0;
  const eyeWide = avg(map.eyeWideLeft, map.eyeWideRight);

  if (smile > 0.35) return { label: "偏积极", detail: `微笑 ${smile.toFixed(2)}` };
  if (frown > 0.25 || browDown > 0.3) return { label: "偏紧绷", detail: "皱眉 / 嘴角下压" };
  if (eyeWide > 0.35 && browUp > 0.25) return { label: "偏警觉", detail: "眉眼张开" };
  if (jaw > 0.35) return { label: "张口", detail: "可能说话或哈欠" };
  return { label: "中性", detail: "表情平稳" };
}

function avg(...xs) {
  const vals = xs.filter((v) => typeof v === "number");
  if (!vals.length) return 0;
  return vals.reduce((a, b) => a + b, 0) / vals.length;
}

export class RunningBaseline {
  constructor() {
    this.hrs = [];
    this.rmssds = [];
  }

  reset() {
    this.hrs = [];
    this.rmssds = [];
  }

  push({ hr, rmssd }) {
    if (hr != null) {
      this.hrs.push(hr);
      if (this.hrs.length > 40) this.hrs.shift();
    }
    if (rmssd != null) {
      this.rmssds.push(rmssd);
      if (this.rmssds.length > 20) this.rmssds.shift();
    }
  }

  snapshot() {
    return {
      hr: mean(this.hrs),
      rmssd: mean(this.rmssds),
    };
  }
}

function mean(arr) {
  if (!arr.length) return null;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}
