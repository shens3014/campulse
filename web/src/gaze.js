const EYES = [
  [33, 133, 159, 145, 468],
  [362, 263, 386, 374, 473],
];
const CALIBRATION_S = 2;
const AWAY_S = 0.8;
const RETURN_S = 0.3;
const MAX_GAP_S = 0.35;
const HORIZONTAL_LIMIT = 0.12;
const VERTICAL_LIMIT = 0.08;

function eyePosition(points, indices, width, height) {
  const landmarks = indices.map(i => points[i]);
  if (landmarks.some(p => !p || !(p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1))) return null;
  const [left, right, upper, lower, iris] = landmarks;
  const dx = (right.x - left.x) * width;
  const dy = (right.y - left.y) * height;
  const span = Math.hypot(dx, dy);
  if (span < Math.max(12, width * 0.016) || dx < span * 0.5) return null;

  // Project into the eye's own axes, correcting for video aspect ratio and head roll.
  const vertical = (a, b) => ((a.y - b.y) * height * dx - (a.x - b.x) * width * dy) / (span * span);
  const x = ((iris.x - left.x) * width * dx + (iris.y - left.y) * height * dy) / (span * span) - 0.5;
  const y = (vertical(iris, upper) + vertical(iris, lower)) / 2;
  const open = vertical(lower, upper);
  if (Math.abs(x) > 0.55 || Math.abs(y) > 0.3 || open < 0.1) return null;
  return { x, y, open };
}

function observation(points, matrix, width, height) {
  if (!points || !(width > 0 && height > 0) || matrix?.rows !== 4 || matrix.columns !== 4) return null;
  // MediaPipe packs the transform column-major. The third column points out of the face.
  const x = matrix.data?.[8], y = matrix.data?.[9], z = matrix.data?.[10];
  if (![x, y, z].every(Number.isFinite) || z <= 0) return null;
  const yaw = Math.atan2(x, z);
  const pitch = -Math.atan2(y, Math.hypot(x, z));
  if (Math.abs(yaw) > 0.8 || Math.abs(pitch) > 0.8) return null;
  const eyes = EYES.map(indices => eyePosition(points, indices, width, height));
  if (eyes.some(eye => !eye)) return null;
  return { yaw, pitch, eyes };
}

function middle(samples, select) {
  const values = samples.map(select).sort((a, b) => a - b);
  return (values[Math.floor((values.length - 1) / 2)] + values[Math.floor(values.length / 2)]) / 2;
}

function steady(sample, anchor) {
  return Math.abs(sample.yaw - anchor.yaw) < 0.12 && Math.abs(sample.pitch - anchor.pitch) < 0.12 &&
    sample.eyes.every((eye, i) => Math.abs(eye.x - anchor.eyes[i].x) < 0.07 &&
      Math.abs(eye.y - anchor.eyes[i].y) < 0.05);
}

export class GazeTracker {
  constructor() {
    this.reset();
  }

  reset() {
    this.reference = null;
    this.samples = [];
    this.calibrationStart = null;
    this.lastValidT = null;
    this.clearDecision();
  }

  clearDecision() {
    this.pending = null;
    this.pendingSince = null;
    this.status = "checking";
    this.direction = null;
  }

  update(t, points, matrix, width, height) {
    if (this.lastValidT != null && (t <= this.lastValidT || t - this.lastValidT > MAX_GAP_S)) {
      this.samples = [];
      this.clearDecision();
    }
    const sample = Number.isFinite(t) ? observation(points, matrix, width, height) : null;
    if (!sample || this.reference && sample.eyes.some((eye, i) => eye.open < this.reference.eyes[i].open * 0.55)) {
      this.clearDecision();
      return { status: "unavailable" };
    }
    this.lastValidT = t;

    if (!this.reference) {
      if (!this.samples.length || !steady(sample, this.samples[0])) {
        this.samples = [];
        this.calibrationStart = t;
      }
      this.samples.push(sample);
      if (t - this.calibrationStart < CALIBRATION_S || this.samples.length < 8) {
        return { status: "calibrating" };
      }
      this.reference = {
        yaw: middle(this.samples, s => s.yaw),
        pitch: middle(this.samples, s => s.pitch),
        eyes: EYES.map((_, i) => ({
          x: middle(this.samples, s => s.eyes[i].x),
          y: middle(this.samples, s => s.eyes[i].y),
          open: middle(this.samples, s => s.eyes[i].open),
        })),
      };
      this.samples = [];
      this.status = "forward";
      return { status: this.status };
    }

    const [first, second] = sample.eyes.map((eye, i) => ({
      x: eye.x - this.reference.eyes[i].x,
      y: eye.y - this.reference.eyes[i].y,
    }));
    if (Math.abs(first.x - second.x) > 0.16 || Math.abs(first.y - second.y) > 0.12) {
      this.clearDecision();
      return { status: "unavailable" };
    }
    // Approximate combined gaze. Eyes counter-rotating toward the reference offset a head turn.
    const x = ((first.x + second.x) / 2 + 0.43 * (sample.yaw - this.reference.yaw)) / HORIZONTAL_LIMIT;
    const y = ((first.y + second.y) / 2 + 0.3 * (sample.pitch - this.reference.pitch)) / VERTICAL_LIMIT;
    const distance = Math.max(Math.abs(x), Math.abs(y));
    const target = distance >= (this.status === "away" ? 0.72 : 1) ? "away" : "forward";
    if (target !== this.pending) {
      this.pending = target;
      this.pendingSince = t;
    }
    if (t - this.pendingSince >= (target === "away" ? AWAY_S : RETURN_S)) {
      this.status = target;
      // The selfie preview is mirrored; report the viewer's own left and right.
      this.direction = target === "away"
        ? Math.abs(x) >= Math.abs(y) ? (x > 0 ? "左" : "右") : (y > 0 ? "下" : "上")
        : null;
    }
    return { status: this.status, direction: this.direction };
  }
}
