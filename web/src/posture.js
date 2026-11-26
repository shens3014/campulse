/** Relative upper-body posture, not a spinal-angle measurement. */
export class PostureTracker {
  constructor() { this.reset(); }
  reset() { this.baseline = null; this.samples = []; this.badSince = null; this.lastT = null; this.current = null; }
  calibrate() { this.baseline = null; this.samples = []; this.badSince = null; }
  update(points, t, width, height) {
    const invalid = () => { this.badSince = null; this.samples = []; this.current = null; return { label: '无法判断', detail: '请正对摄像头，露出头部和双肩', alert: false }; };
    if (!Number.isFinite(t) || !width || !height) return invalid();
    if (this.lastT != null && (t <= this.lastT || t - this.lastT > 1)) { this.badSince = null; this.samples = []; }
    this.lastT = t;
    const pts = [0, 11, 12].map(i => points?.[i]);
    if (pts.some(p => !p || !Number.isFinite(p.x) || !Number.isFinite(p.y) || !(p.visibility >= 0.7) || p.x <= 0.02 || p.x >= 0.98 || p.y <= 0.02 || p.y >= 0.98)) return invalid();
    const [nose, left, right] = pts.map(p => ({x: p.x * width, y: p.y * height}));
    const span = Math.abs(left.x - right.x);
    if (span < width * 0.12) return invalid();
    const current = { tilt: (left.y - right.y) / span, offset: (nose.x - (left.x + right.x) / 2) / span, height: ((left.y + right.y) / 2 - nose.y) / span };
    this.current = current;
    if (!this.baseline) {
      this.samples.push({ ...current, t });
      if (t - this.samples[0].t < 3 || this.samples.length < 10) return {label: '校准中', detail: '自然坐直，保持正对摄像头 3 秒', alert: false};
      const keys = ['tilt', 'offset', 'height'];
      if (keys.some(k => Math.max(...this.samples.map(s => s[k])) - Math.min(...this.samples.map(s => s[k])) > 0.12)) { this.samples = []; return {label: '请保持稳定', detail: '校准时尽量不移动', alert: false}; }
      this.baseline = Object.fromEntries(keys.map(k => [k, this.samples.reduce((s,p) => s+p[k],0)/this.samples.length]));
      this.samples = [];
    }
    const b = this.baseline;
    const reasons = [];
    const issues = [];
    const tips = [];
    if (Math.abs(current.tilt - b.tilt) > 0.12) { reasons.push('肩线倾斜'); issues.push('shoulders'); tips.push('放松双肩，让两侧肩膀回到校准高度，避免单侧支撑'); }
    if (Math.abs(current.offset - b.offset) > 0.18) { reasons.push('头部偏向一侧'); issues.push('head'); tips.push('把头部移回双肩中间，屏幕放在正前方'); }
    if (current.height < b.height - 0.15) { reasons.push('头肩距离缩短'); issues.push('neck'); tips.push('轻轻抬头、放松肩膀，调整屏幕高度，避免刻意挺颈'); }
    if (!reasons.length) { this.badSince = null; return {label: '接近基准', detail: '当前上身姿态接近校准时', alert: false}; }
    if (this.badSince == null) this.badSince = t;
    const seconds = Math.max(0, t - this.badSince);
    return {label: seconds >= 10 ? '调整坐姿' : '姿态偏离', detail: `${reasons.join('、')} · 持续 ${Math.floor(seconds)} 秒。${tips.join('；')}`, issues, alert: seconds >= 10};
  }
}
