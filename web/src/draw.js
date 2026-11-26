import { convexHull, ROI_REGIONS } from "./rppg.js";

const OVAL = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
  400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
  54, 103, 67, 109,
];

/**
 * Map MediaPipe normalized landmarks onto a canvas that mirrors a
 * `object-fit: cover` video (same CSS box). Without this, the oval looks
 * too small whenever the video aspect ≠ the viewport aspect.
 */
export function landmarkToCover(lm, videoW, videoH, canvasW, canvasH) {
  if (!videoW || !videoH) {
    return { x: lm.x * canvasW, y: lm.y * canvasH };
  }
  const videoAspect = videoW / videoH;
  const canvasAspect = canvasW / canvasH;
  let scale;
  let offsetX = 0;
  let offsetY = 0;
  if (videoAspect > canvasAspect) {
    scale = canvasH / videoH;
    offsetX = (videoW * scale - canvasW) / 2;
  } else {
    scale = canvasW / videoW;
    offsetY = (videoH * scale - canvasH) / 2;
  }
  return {
    x: lm.x * videoW * scale - offsetX,
    y: lm.y * videoH * scale - offsetY,
  };
}

export function drawOverlay(ctx, landmarks, { closed, videoWidth = 0, videoHeight = 0 } = {}) {
  const { width, height } = ctx.canvas;
  ctx.clearRect(0, 0, width, height);
  if (!landmarks?.length) return;

  const toCanvas = (p) => landmarkToCover(p, videoWidth, videoHeight, width, height);

  ctx.strokeStyle = "rgba(125, 211, 199, 0.55)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  OVAL.forEach((idx, i) => {
    const p = landmarks[idx];
    if (!p) return;
    const { x, y } = toCanvas(p);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.closePath();
  ctx.stroke();

  ctx.fillStyle = closed ? "rgba(180, 83, 9, 0.28)" : "rgba(15, 118, 110, 0.22)";
  for (const indices of Object.values(ROI_REGIONS)) {
    const pts = indices.map((i) => landmarks[i]).filter(Boolean).map(toCanvas);
    if (pts.length < 3) continue;
    const hull = convexHull(pts);
    ctx.beginPath();
    hull.forEach(({ x, y }, i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    ctx.closePath();
    ctx.fill();
  }
}

export function drawHrChart(canvas, history) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 960;
  const cssH = 160;
  canvas.width = Math.floor(cssW * dpr);
  canvas.height = Math.floor(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  ctx.strokeStyle = "rgba(20, 32, 28, 0.1)";
  ctx.lineWidth = 1;
  for (let i = 0; i < 4; i++) {
    const y = 20 + ((cssH - 40) * i) / 3;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(cssW, y);
    ctx.stroke();
  }

  if (!history?.length) {
    ctx.fillStyle = "rgba(61, 79, 71, 0.55)";
    ctx.font = "13px DM Sans, sans-serif";
    ctx.fillText("开始测量后这里会显示心率曲线", 12, cssH / 2);
    return;
  }

  const hrs = history.map((h) => h.hr);
  const min = Math.min(...hrs) - 4;
  const max = Math.max(...hrs) + 4;
  const span = Math.max(8, max - min);
  const t0 = history[0].t;
  const t1 = history[history.length - 1].t;
  const tSpan = Math.max(1, t1 - t0);

  ctx.strokeStyle = "#0f766e";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  history.forEach((h, i) => {
    const x = ((h.t - t0) / tSpan) * (cssW - 8) + 4;
    const y = cssH - 20 - ((h.hr - min) / span) * (cssH - 40);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  const last = history[history.length - 1];
  const lx = ((last.t - t0) / tSpan) * (cssW - 8) + 4;
  const ly = cssH - 20 - ((last.hr - min) / span) * (cssH - 40);
  ctx.fillStyle = "#0b4f4a";
  ctx.beginPath();
  ctx.arc(lx, ly, 4, 0, Math.PI * 2);
  ctx.fill();
}
