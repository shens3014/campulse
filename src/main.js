import {
  FaceLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";
import { RppgEngine } from "./rppg.js";
import { BlinkTracker } from "./blink.js";
import { affectFromBlendshapes, fatigueLabel, RunningBaseline, stressLabel } from "./physio.js";
import { drawHrChart, drawOverlay } from "./draw.js";

const els = {
  video: document.getElementById("video"),
  overlay: document.getElementById("overlay"),
  startBtn: document.getElementById("startBtn"),
  stopBtn: document.getElementById("stopBtn"),
  hrDisplay: document.getElementById("hrDisplay"),
  statusLine: document.getElementById("statusLine"),
  warmup: document.getElementById("warmup"),
  sqiValue: document.getElementById("sqiValue"),
  blinkValue: document.getElementById("blinkValue"),
  rrValue: document.getElementById("rrValue"),
  rmssdValue: document.getElementById("rmssdValue"),
  stressValue: document.getElementById("stressValue"),
  stressHint: document.getElementById("stressHint"),
  fatigueValue: document.getElementById("fatigueValue"),
  fatigueHint: document.getElementById("fatigueHint"),
  affectValue: document.getElementById("affectValue"),
  affectHint: document.getElementById("affectHint"),
  fpsValue: document.getElementById("fpsValue"),
  hrChart: document.getElementById("hrChart"),
};

const SAMPLE_W = 320;
const SAMPLE_H = 240;

let faceLandmarker = null;
let stream = null;
let running = false;
let rafId = 0;
let lastVideoTime = -1;
let frames = 0;
let fpsT0 = performance.now();

const rppg = new RppgEngine();
const blink = new BlinkTracker();
const baseline = new RunningBaseline();
const sampleCanvas = document.createElement("canvas");
sampleCanvas.width = SAMPLE_W;
sampleCanvas.height = SAMPLE_H;
const sampleCtx = sampleCanvas.getContext("2d", { willReadFrequently: true });
const overlayCtx = els.overlay.getContext("2d");

els.startBtn.addEventListener("click", start);
els.stopBtn.addEventListener("click", stop);
window.addEventListener("resize", () => syncOverlaySize());

init();

async function init() {
  try {
    els.statusLine.textContent = "正在加载 Face Landmarker…";
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numFaces: 1,
      outputFaceBlendshapes: true,
    });
    els.startBtn.disabled = false;
    els.statusLine.textContent = "模型就绪。点击开始测量，允许摄像头权限。";
    drawHrChart(els.hrChart, []);
  } catch (err) {
    console.error(err);
    els.statusLine.textContent =
      "模型加载失败。请检查网络后刷新（需访问 jsDelivr / Google Storage）。";
  }
}

async function start() {
  if (!faceLandmarker || running) return;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: "user",
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
    });
  } catch (err) {
    console.error(err);
    els.statusLine.textContent = "无法打开摄像头。请在浏览器设置中允许相机权限。";
    return;
  }

  els.video.srcObject = stream;
  await els.video.play();
  syncOverlaySize();

  rppg.reset();
  blink.reset();
  baseline.reset();
  running = true;
  lastVideoTime = -1;
  frames = 0;
  fpsT0 = performance.now();
  els.startBtn.disabled = true;
  els.stopBtn.disabled = false;
  els.warmup.classList.add("visible");
  els.statusLine.textContent = "测量中 · 请保持正脸与稳定光线";
  loop();
}

function stop() {
  running = false;
  if (rafId) cancelAnimationFrame(rafId);
  rafId = 0;
  if (stream) {
    for (const track of stream.getTracks()) track.stop();
    stream = null;
  }
  els.video.srcObject = null;
  overlayCtx.clearRect(0, 0, els.overlay.width, els.overlay.height);
  els.startBtn.disabled = !faceLandmarker;
  els.stopBtn.disabled = true;
  els.warmup.classList.remove("visible");
  els.statusLine.textContent = "已停止。数据仅留在本次会话内存中。";
}

function syncOverlaySize() {
  const rect = els.video.getBoundingClientRect();
  els.overlay.width = Math.max(1, Math.floor(rect.width));
  els.overlay.height = Math.max(1, Math.floor(rect.height));
}

function loop() {
  if (!running) return;
  rafId = requestAnimationFrame(loop);
  const video = els.video;
  if (video.readyState < 2) return;
  if (video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;

  const nowMs = performance.now();
  const result = faceLandmarker.detectForVideo(video, nowMs);
  const landmarks = result.faceLandmarks?.[0];
  const tSec = nowMs / 1000;

  frames += 1;
  if (nowMs - fpsT0 >= 1000) {
    els.fpsValue.textContent = String(Math.round((frames * 1000) / (nowMs - fpsT0)));
    frames = 0;
    fpsT0 = nowMs;
  }

  if (!landmarks) {
    drawOverlay(overlayCtx, null);
    els.statusLine.textContent = "未检测到面部 · 请移入画面中央";
    els.warmup.classList.add("visible");
    return;
  }

  sampleCtx.drawImage(video, 0, 0, SAMPLE_W, SAMPLE_H);
  const imageData = sampleCtx.getImageData(0, 0, SAMPLE_W, SAMPLE_H);
  rppg.pushFrame(landmarks, imageData, SAMPLE_W, SAMPLE_H, tSec);
  const phys = rppg.estimate(tSec);
  const eye = blink.update(landmarks, tSec);
  drawOverlay(overlayCtx, landmarks, { closed: eye.closed });

  const categories = result.faceBlendshapes?.[0]?.categories;
  const affect = affectFromBlendshapes(categories);

  if (!phys.warming && phys.hr != null) {
    baseline.push({ hr: phys.hr, rmssd: phys.rmssd });
  }
  const base = baseline.snapshot();
  const stress = stressLabel({
    hr: phys.hr,
    rmssd: phys.rmssd,
    sqi: phys.sqi,
    baseline: base,
  });
  const fatigue = fatigueLabel({ blinkRate: eye.rate, perclos: eye.perclos });

  updateUi({ phys, eye, stress, fatigue, affect });
  drawHrChart(els.hrChart, rppg.hrHistory);
}

function updateUi({ phys, eye, stress, fatigue, affect }) {
  if (phys.warming || phys.hr == null) {
    els.hrDisplay.textContent = "--";
    const pct = Math.round(Math.min(1, phys.progress || 0) * 100);
    els.statusLine.textContent = `预热中 ${pct}% · 保持静止约 8–12 秒`;
    els.warmup.classList.add("visible");
  } else {
    els.hrDisplay.textContent = phys.hr.toFixed(0);
    els.warmup.classList.remove("visible");
    const sqiTxt = phys.sqi != null ? phys.sqi.toFixed(2) : "--";
    els.statusLine.textContent =
      phys.sqi != null && phys.sqi < 0.3
        ? `信号偏弱 (SQI ${sqiTxt}) · 改善光线或减少晃动`
        : `测量中 · SQI ${sqiTxt}`;
  }

  els.sqiValue.textContent = phys.sqi != null ? phys.sqi.toFixed(2) : "--";
  els.blinkValue.textContent = eye.rate != null ? String(eye.rate) : "--";
  els.rrValue.textContent = phys.rr != null ? phys.rr.toFixed(0) : "--";
  els.rmssdValue.textContent = phys.rmssd != null ? phys.rmssd.toFixed(0) : "--";
  els.stressValue.textContent = labelZh(stress.level);
  els.stressHint.textContent = stress.detail;
  els.fatigueValue.textContent = labelZh(fatigue.level);
  els.fatigueHint.textContent = fatigue.detail;
  els.affectValue.textContent = affect.label;
  els.affectHint.textContent = affect.detail;
}

function labelZh(level) {
  const map = {
    warming_up: "预热中",
    low: "偏低",
    moderate: "适中",
    elevated: "偏高",
    high: "较高",
    alert: "清醒",
    mild: "轻度",
    marked: "明显",
  };
  return map[level] || level;
}
