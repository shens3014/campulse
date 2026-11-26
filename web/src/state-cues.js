// Visible expression and eye-activity cues. Thresholds are prototype settings.
// Neutral / unsettled frames show "观察中" — not an error, just no strong cue yet.
const WAIT = '观察中';

function irisPosition(p) {
  const positions = [];
  for (const [iris, left, right] of [[468, 33, 133], [473, 362, 263]]) {
    if (!p?.[iris] || !p[left] || !p[right]) return null;
    const span = p[right].x - p[left].x;
    const x = (p[iris].x - p[left].x) / span;
    if (!Number.isFinite(x) || Math.abs(span) < 0.01 || x < -0.1 || x > 1.1) return null;
    positions.push(x);
  }
  return (positions[0] + positions[1]) / 2;
}

export class StateCues {
  constructor() { this.reset(); }

  reset() {
    this.frames = [];
    this.since = {};
    this.previous = {};
    this.lastT = null;
  }

  sustained(axis, label, t, seconds) {
    if (label !== this.previous[axis]) {
      this.previous[axis] = label;
      this.since[axis] = t;
    }
    return label && t - this.since[axis] >= seconds ? label : WAIT;
  }

  update(t, categories, points, eye, awake, qualityOk) {
    if (this.lastT != null && (t <= this.lastT || t - this.lastT > 0.5)) this.reset();
    if (!qualityOk || !Number.isFinite(t) || !categories?.length || !Number.isFinite(eye?.ear)) {
      this.reset();
      return { expression: WAIT, activity: WAIT };
    }
    this.lastT = t;
    const scores = Object.fromEntries(categories.map(c => [c.categoryName, c.score]));
    const pair = key => Math.min(scores[key + 'Left'], scores[key + 'Right']);
    const smile = pair('mouthSmile'), frown = pair('mouthFrown'), brow = pair('browDown');
    const press = pair('mouthPress'), inner = scores.browInnerUp, jaw = scores.jawOpen;
    const cheek = pair('cheekSquint');
    const features = [smile, frown, brow, press, inner, jaw, cheek];
    if (!features.every(x => Number.isFinite(x) && x >= 0 && x <= 1)) {
      this.reset();
      return { expression: WAIT, activity: WAIT };
    }
    const matches = [];
    if (jaw < 0.35 && !eye.closed) {
      if (smile >= 0.35 && cheek >= 0.18) matches.push('开心样');
      if (frown >= 0.24 && inner >= 0.22) matches.push('难过样');
      if (brow >= 0.30 && press >= 0.20) matches.push('愤怒样');
    }
    const expression = this.sustained('expression', matches.length === 1 ? matches[0] : null, t, 0.6);
    const gaze = irisPosition(points);
    this.frames.push({ t, gaze: eye.closed ? null : gaze, movement: Math.max(...features) });
    while (this.frames.length && t - this.frames[0].t > 4) this.frames.shift();
    let candidate = null;
    if (eye.rate != null && awake?.perclos != null && eye.perclos != null &&
        eye.perclos > awake.perclos + 0.06) {
      candidate = '疲惫样';
    } else if (t - this.frames[0].t >= 3.5 && !eye.closed && gaze != null) {
      const visible = this.frames.filter(f => f.gaze != null);
      if (visible.length >= this.frames.length * 0.8) {
        const xs = visible.map(f => f.gaze).sort((a,b) => a-b);
        const spread = xs[Math.floor(xs.length * 0.9)] - xs[Math.floor(xs.length * 0.1)];
        if (spread < 0.055 && visible.every(f => f.movement < 0.22)) candidate = '呆滞样';
        else if (spread > 0.12 && eye.rate != null && awake?.perclos != null &&
                 eye.perclos != null && eye.perclos <= awake.perclos + 0.03) candidate = '精神样';
      }
    }
    return { expression, activity: this.sustained('activity', candidate, t, 1) };
  }
}

export const cueDetails = {
  '开心样': '嘴角上扬、眼周收缩', '难过样': '眉心上提、嘴角下压',
  '愤怒样': '压眉、抿唇', '疲惫样': '较个人清醒时闭眼占比升高',
  '呆滞样': '持续定视、面部动作少，阅读也可出现', '精神样': '睁眼扫视、闭眼占比接近清醒对照',
};
