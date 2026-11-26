/** Lightweight stress / fatigue / affect labels inspired by fusion + affect modules. */

const HRV_RANK = { low: 0, moderate: 1, high: 2 };

/**
 * Compare this measurement with a previously saved awake rest.
 * The mean of the current session is not a baseline: at the end, HR and
 * RMSSD sit on that mean and the score collapses to "moderate".
 */
export function stressLabel({ hr, hrvLevel, sqi, rest }) {
  if (hr == null || sqi == null || sqi < 0.25) {
    return { level: "warming_up", detail: "等待稳定信号" };
  }
  const hasRest = rest?.hr != null;
  const baselineHr = hasRest ? rest.hr : 72;
  let score = (hr - baselineHr) / (hasRest ? 8 : 10);
  const saved = HRV_RANK[rest?.hrvLevel];
  const now = HRV_RANK[hrvLevel];
  if (hasRest && saved != null && now != null) score += 0.55 * (saved - now);

  const detail = hasRest
    ? null
    : "暂无个人清醒对照，按常见静息粗估";
  if (score < 0.4) {
    return { level: "low", detail: detail ?? "不高于已存静息", score, provisional: !hasRest };
  }
  if (score < 0.95) {
    return { level: "moderate", detail: detail ?? "略高于已存静息", score, provisional: !hasRest };
  }
  if (score < 1.6) {
    return { level: "elevated", detail: detail ?? "高于已存静息", score, provisional: !hasRest };
  }
  return { level: "high", detail: detail ?? "明显高于已存静息", score, provisional: !hasRest };
}

/**
 * Personal fatigue against a saved awake blink baseline.
 * Fixed gates (under 8 / over 28 per minute, closure over 0.12) are not used:
 * they treat someone else's normal blink rate as fatigue.
 */
export function fatigueLabel({ blinkRate, perclos, awake }) {
  if (blinkRate == null) {
    return { level: "warming_up", detail: "采集眨眼中" };
  }
  const hasAwake = awake?.blinkRate != null;
  let score = 0;
  if (hasAwake) {
    const rate0 = awake.blinkRate;
    if (blinkRate < rate0) score += (rate0 - blinkRate) / Math.max(4, rate0 * 0.4);
    if (blinkRate > rate0) score += ((blinkRate - rate0) / Math.max(6, rate0 * 0.5)) * 0.7;
    if (perclos != null && awake.perclos != null && perclos > awake.perclos + 0.03) {
      score += (perclos - awake.perclos - 0.03) * 6;
    }
  } else {
    // Provisional only: soft absolute bands so the UI is not blank before a baseline exists.
    if (blinkRate < 8) score += 0.55;
    else if (blinkRate < 10) score += 0.25;
    if (blinkRate > 28) score += 0.45;
    else if (blinkRate > 24) score += 0.2;
    if (perclos != null && perclos > 0.12) score += (perclos - 0.12) * 5;
  }

  const detail = hasAwake ? null : "暂无清醒眨眼对照，按通用范围粗估";
  if (score < 0.35) return { level: "alert", detail: detail ?? "接近你的清醒眨眼", score, provisional: !hasAwake };
  if (score < 0.8) return { level: "mild", detail: detail ?? "眨眼偏离清醒时", score, provisional: !hasAwake };
  if (score < 1.4) return { level: "marked", detail: detail ?? "偏离清醒时较多", score, provisional: !hasAwake };
  return { level: "high", detail: detail ?? "建议休息", score, provisional: !hasAwake };
}

/** One frame, one vote. The page tallies votes; smoothing the scores would only hold the label. */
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

/** Most common label this session. Same rule at the end as during the run. */
export function dominantLabel(counts) {
  let best = null;
  let n = -1;
  for (const [label, count] of counts) {
    if (count > n) {
      best = label;
      n = count;
    }
  }
  return best;
}

function avg(...xs) {
  const vals = xs.filter((v) => typeof v === "number");
  if (!vals.length) return 0;
  return vals.reduce((a, b) => a + b, 0) / vals.length;
}
