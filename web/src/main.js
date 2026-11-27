import { setupRange } from "./range.js?v=14";
import { setupDepthTest } from "./depth-test.js?v=14";
import { PoseFilter } from "./pose-filter.js?v=14";
import { PostureTracker } from "./posture.js?v=14";
import {
  FaceLandmarker,
  PoseLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";
import { median, RppgEngine } from "./rppg.js?v=15";
import { BlinkTracker } from "./blink.js?v=14";
import { GazeTracker } from "./gaze.js?v=16";
import { affectFromBlendshapes, dominantLabel, fatigueLabel, stressLabel } from "./physio.js?v=14";
import { StateCues, cueDetails } from "./state-cues.js?v=14";
import { loadHistory, saveHistory, loadAwakeRest, saveAwakeRest } from "./baseline.js?v=14";
import { drawHrChart } from "./draw.js?v=14";

const els = {
  expressionCue: document.getElementById("expressionCue"),
  activityCue: document.getElementById("activityCue"),
  cueHint: document.getElementById("cueHint"),
  gazeValue: document.getElementById("gazeValue"),
  gazeHint: document.getElementById("gazeHint"),
  gazeCalibrate: document.getElementById("gazeCalibrate"),
  qualityGuide: document.getElementById("qualityGuide"),
  adaptiveRegions: document.getElementById("adaptiveRegions"),
  sessionHistory: document.getElementById("sessionHistory"),

  video: document.getElementById("video"),
  postureOverlay: document.getElementById("postureOverlay"),
  startBtn: document.getElementById("startBtn"),
  stopBtn: document.getElementById("stopBtn"),
  saveRestBtn: document.getElementById("saveRestBtn"),
  restLine: document.getElementById("restLine"),
  hrDisplay: document.getElementById("hrDisplay"),
  hrUnit: document.getElementById("hrUnit"),
  statusLine: document.getElementById("statusLine"),
  durationSelect: document.getElementById("durationSelect"),
  progressFill: document.getElementById("progressFill"),
  warmup: document.getElementById("warmup"),
  sqiValue: document.getElementById("sqiValue"),
  blinkValue: document.getElementById("blinkValue"),
  rrValue: document.getElementById("rrValue"),
  rmssdValue: document.getElementById("rmssdValue"),
  rmssdHint: document.getElementById("rmssdHint"),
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
const MIN_VALID_ESTIMATES = 8;

const posture = new PostureTracker();
const poseFilter = new PoseFilter();
const postureValue = document.getElementById("postureValue");
const postureHint = document.getElementById("postureHint");
const postureCalibrate = document.getElementById("postureCalibrate");
postureCalibrate.addEventListener("click", () => { posture.calibrate(); postureValue.textContent = "校准中"; postureHint.textContent = "自然坐直，保持 3 秒"; });
let poseLandmarker = null;
let lastPoseMs = -Infinity;
let lastGazeMs = -Infinity;
let measurementDone = false;
let posePoints = null;
let poseState = {};
let faceLandmarker = null;
let stream = null;
let running = false;
let rafId = 0;
let vfcId = 0;
let lastVideoTime = -1;
const USE_VFC = "requestVideoFrameCallback" in HTMLVideoElement.prototype;
let frames = 0;
let fpsT0 = performance.now();

const rppg = new RppgEngine();
const blink = new BlinkTracker();
const gaze = new GazeTracker();
const cues = new StateCues();
const range = setupRange(els.video, () => posePoints, () => running);
const depthTest = setupDepthTest(els.video, () => posePoints, () => running);
const session = newSession(60);
let awake = loadAwakeRest();
let lastResult = null;
const sampleCanvas = document.createElement("canvas");
sampleCanvas.width = SAMPLE_W;
sampleCanvas.height = SAMPLE_H;
const sampleCtx = sampleCanvas.getContext("2d", { willReadFrequently: true });
const postureCtx = els.postureOverlay.getContext("2d");

els.startBtn.addEventListener("click", start);
els.stopBtn.addEventListener("click", () => { if (!measurementDone) finish({ early: true }); stopCamera(); });
els.saveRestBtn.addEventListener("click", saveRest);
els.gazeCalibrate.addEventListener("click", calibrateGaze);
window.addEventListener("resize", () => syncOverlaySize());
showRestLine();
showHistory();

init();

function newSession(durationSec) {
  return {
    durationSec,
    startT: 0,
    usable: 0,
    lastValidT: null,
    fps: null,
    hrs: [],
    sqis: [],
    rrs: [],
    affects: new Map(),
    lastEye: null,
    lastGoodEye: null,
  };
}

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
      outputFacialTransformationMatrixes: true,
    });
    try {
      poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task", delegate: "GPU" },
        runningMode: "VIDEO", numPoses: 3,
      });
      postureValue.textContent = "等待开始";
    } catch (err) {
      console.error("Posture model unavailable", err);
      postureValue.textContent = "加载失败";
      postureHint.textContent = "坐姿模型加载失败，其余测量仍可使用";
    }
    els.startBtn.disabled = false;
    els.statusLine.textContent = "模型就绪。选择时长后点击开始测量，允许摄像头权限。";
    drawHrChart(els.hrChart, []);
  } catch (err) {
    console.error(err);
    els.statusLine.textContent =
      "模型加载失败。请检查网络后刷新（需访问 jsDelivr / Google Storage）。";
  }
}

async function start() {
  if (!faceLandmarker || els.startBtn.disabled) return;
  els.startBtn.disabled = true;
  els.statusLine.textContent = "正在打开摄像头…";
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: "user",
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30 },
      },
    });
    els.video.srcObject = stream;
    await els.video.play();
  } catch (err) {
    console.error(err);
    stopCamera();
    els.statusLine.textContent = "无法启动摄像头。请检查设备与浏览器相机权限后重试。";
    return;
  }

  syncOverlaySize();

  measurementDone = false;
  posePoints = null;
  poseState = {};
  rppg.reset();
  blink.reset();
  cues.reset();
  calibrateGaze();
  lastGazeMs = -Infinity;
  els.gazeCalibrate.disabled = false;
  els.expressionCue.textContent = els.activityCue.textContent = '采集中';
  els.cueHint.textContent = '保持正脸，观察面部动作与视线变化。';
  els.qualityGuide.textContent = '检查中，请将脸移入画面。';
  rppg.adaptiveRegions = els.adaptiveRegions.checked;
  els.adaptiveRegions.disabled = true;
  posture.reset();
  poseFilter.reset();
  depthTest.reset();
  range.reset();
  lastPoseMs = -Infinity;
  postureCalibrate.disabled = !poseLandmarker;
  if (poseLandmarker) { postureValue.textContent = "校准中"; postureHint.textContent = "自然坐直，露出双肩并保持 3 秒"; }
  lastResult = null;
  Object.assign(session, newSession(Number(els.durationSelect.value) || 60));
  session.startT = performance.now() / 1000;
  running = true;
  lastVideoTime = -1;
  frames = 0;
  fpsT0 = performance.now();
  els.stopBtn.disabled = false;
  els.durationSelect.disabled = true;
  els.hrDisplay.textContent = "--";
  els.hrUnit.textContent = "心率 BPM · 实时";
  for (const field of ['sqiValue','rrValue','blinkValue','rmssdValue','fatigueValue','stressValue','affectValue','fpsValue']) {
    els[field].textContent = '--';
  }
  els.fatigueHint.textContent = els.stressHint.textContent = els.affectHint.textContent = '等待本次测量';
  els.rmssdHint.textContent = "要 30 秒以上的干净脉搏";
  els.saveRestBtn.disabled = true;
  els.saveRestBtn.textContent = "存为清醒对照";
  els.progressFill.style.width = "0%";
  els.warmup.classList.remove("visible");
  els.statusLine.textContent = "测量中 · 信号建立约 2–3 秒";
  drawHrChart(els.hrChart, []);
  loop();
}

function stopCamera() {
  depthTest.reset();
  range.reset();
  running = false;
  postureCalibrate.disabled = true;
  els.gazeCalibrate.disabled = true;
  gaze.reset();
  showGaze({ status: "idle" });
  if (rafId) cancelAnimationFrame(rafId);
  if (vfcId) els.video.cancelVideoFrameCallback(vfcId);
  rafId = 0;
  vfcId = 0;
  if (stream) {
    for (const track of stream.getTracks()) track.stop();
    stream = null;
  }
  els.video.srcObject = null;
  postureCtx.clearRect(0, 0, els.postureOverlay.width, els.postureOverlay.height);
  els.startBtn.disabled = !faceLandmarker;
  els.stopBtn.disabled = true;
  els.durationSelect.disabled = false;
  els.adaptiveRegions.disabled = false;
  els.warmup.classList.remove("visible");
}

function syncOverlaySize() {
  const rect = els.video.getBoundingClientRect();
  els.postureOverlay.width = Math.max(1, Math.floor(rect.width));
  els.postureOverlay.height = Math.max(1, Math.floor(rect.height));
}

function scheduleNext() {
  if (USE_VFC) vfcId = els.video.requestVideoFrameCallback(loop);
  else rafId = requestAnimationFrame(() => loop());
}

function loop(_now, meta) {
  if (!running) return;
  scheduleNext();
  const video = els.video;
  if (video.readyState < 2) return;
  if (!meta) {
    if (video.currentTime === lastVideoTime) return;
    lastVideoTime = video.currentTime;
  }

  const nowMs = performance.now();
  // rPPG needs when the frame was exposed, not when we got around to processing it.
  const tSec = (meta?.captureTime ?? nowMs) / 1000;
  const elapsed = nowMs / 1000 - session.startT;
  els.progressFill.style.width = `${Math.min(100, (elapsed / session.durationSec) * 100)}%`;
  if (!measurementDone && elapsed >= session.durationSec) finish();

  if (nowMs - lastPoseMs >= 200) {
    lastPoseMs = nowMs;
    updatePosture(video, nowMs);
    drawPosturePreview();
    depthTest.render();
    range.render();
  }
  // Keep gaze available with the camera preview after the heart-rate timer ends.
  if (measurementDone && nowMs - lastGazeMs < 100) return;
  const result = faceLandmarker.detectForVideo(video, nowMs);
  const landmarks = result.faceLandmarks?.[0];
  lastGazeMs = nowMs;
  showGaze(gaze.update(tSec, landmarks, result.facialTransformationMatrixes?.[0], video.videoWidth, video.videoHeight));
  if (measurementDone) return;

  frames += 1;
  if (nowMs - fpsT0 >= 1000) {
    session.fps = Math.round((frames * 1000) / (nowMs - fpsT0));
    els.fpsValue.textContent = String(session.fps);
    frames = 0;
    fpsT0 = nowMs;
  }

  if (!landmarks) {
    session.lastValidT = null;
    // Keep last good blink / metrics on brief face loss; do not wipe the trackers.
    if (session.lastGoodEye?.rate != null) els.blinkValue.textContent = String(session.lastGoodEye.rate);
    els.expressionCue.textContent = els.activityCue.textContent = '观察中';
    els.cueHint.textContent = els.qualityGuide.textContent = '请将脸移入画面。';
    els.statusLine.textContent = `${timeTag(elapsed)} · 未检测到面部 · 请移入画面中央`;
    return;
  }

  const eye = blink.update(landmarks, tSec);
  // Blink frames spike the RGB trace. Skip them; gaps under 0.5 s are interpolated.
  sampleCtx.drawImage(video, 0, 0, SAMPLE_W, SAMPLE_H);
  const imageData = sampleCtx.getImageData(0, 0, SAMPLE_W, SAMPLE_H);
  rppg.pushFrame(landmarks, imageData, SAMPLE_W, SAMPLE_H, tSec, !eye.closed);
  const phys = rppg.estimate(tSec);
  const categories = result.faceBlendshapes?.[0]?.categories;
  const advice = qualityAdvice(rppg.frameQuality, landmarks, phys);
  // Keep blink continuity across short quality dips so the 60s summary still has a rate.
  session.lastEye = eye;
  if (eye.rate != null) session.lastGoodEye = { rate: eye.rate, perclos: eye.perclos };
  els.qualityGuide.textContent = advice || '机位与光照合适，请保持当前姿态。';
  const state = cues.update(tSec, categories, landmarks, eye, awake, !advice);
  els.expressionCue.textContent = state.expression;
  els.activityCue.textContent = state.activity;
  const evidence = [cueDetails[state.expression], cueDetails[state.activity]].filter(Boolean);
  els.cueHint.textContent = advice || evidence.join(' · ') ||
    (state.expression === '观察中' && state.activity === '观察中'
      ? '面部平稳，暂无突出表情或眼部线索。'
      : '观察持续动作中。');
  const validNow = !advice && phys.accepted && !eye.closed && rppg.samples.at(-1)?.t === tSec && rppg.samples.at(-1).stable;
  if (validNow && session.lastValidT != null && tSec-session.lastValidT > 0 && tSec-session.lastValidT <= 0.5) {
    session.usable += tSec-session.lastValidT;
  }
  session.lastValidT = validNow ? tSec : null;
  const vote = affectFromBlendshapes(categories);
  if (vote.label !== "—") session.affects.set(vote.label, (session.affects.get(vote.label) || 0) + 1);
  const affect = {
    label: dominantLabel(session.affects) ?? "—",
    detail: "出现最多的一类，不是逐帧更准",
  };

  if (phys.fresh && phys.rawHr != null && phys.sqi != null) {
    session.hrs.push(phys.rawHr);
    session.sqis.push(phys.sqi);
  }
  // Keep RR samples even during brief quality dips so the 60s summary can still report breathing.
  if (phys.fresh && phys.rr != null) session.rrs.push(phys.rr);

  const eyeForUi = session.lastGoodEye ?? eye;
  const stress = stressLabel({
    hr: phys.hr,
    hrvLevel: phys.hrvLevel,
    sqi: phys.sqi,
    rest: awake,
  });
  const fatigue = fatigueLabel({
    blinkRate: eyeForUi.rate,
    perclos: eyeForUi.perclos,
    awake,
  });

  updateLiveUi({ phys, eye: eyeForUi, stress, fatigue, affect, elapsed });
  if (phys.fresh) drawHrChart(els.hrChart, rppg.hrHistory);
}

const GAZE_LABELS = {
  idle: ["等待摄像头", "开启后，自然看向平时的正前方约 2 秒。"],
  calibrating: ["校准中", "保持自然坐姿，看向平时的正前方约 2 秒。"],
  checking: ["观察中", "正在确认视线方向。"],
  forward: ["看向前方", "视线在本次校准的正前方附近。"],
  unavailable: ["暂无法判断", "请让双眼清晰入镜，并保持足够的正面光线。"],
  away: ["视线偏离", "视线持续偏离本次校准的正前方。"],
};

function showGaze({ status, direction }) {
  const [label, hint] = GAZE_LABELS[status];
  const value = direction ? `${label} · 偏${direction}` : label;
  if (els.gazeValue.textContent !== value) els.gazeValue.textContent = value;
  if (els.gazeHint.textContent !== hint) els.gazeHint.textContent = hint;
  if (els.gazeValue.dataset.status !== status) els.gazeValue.dataset.status = status;
}

function calibrateGaze() {
  gaze.reset();
  showGaze({ status: "calibrating" });
}

function qualityAdvice(frame, points, phys) {
  if (!frame || !(frame.scale >= 0.14)) return '请稍靠近镜头，让脸部清晰入镜。';
  const left = points[234], right = points[454], nose = points[1];
  if (!left || !right || !nose || Math.abs(nose.x-(left.x+right.x)/2) > frame.scale*0.18) return '请正对镜头。';
  const values = Object.values(frame.regions).map(r => r.luma);
  if (Math.min(...values) < 40) return '面部偏暗，请增加正面光线。';
  if (Math.max(...values) > 225) return '面部过亮，请避开直射光。';
  if (Math.max(...values)-Math.min(...values) > 55) return '面部两侧光照不均，请面向光源。';
  if (phys.motion) return '请保持头部稳定。';
  if (session.fps != null && session.fps < 10) return '帧率偏低，请关闭其他占用摄像头或算力的应用。';
  return '';
}

function timeTag(elapsed) {
  return `${Math.min(session.durationSec, Math.floor(elapsed))} / ${session.durationSec} 秒`;
}

function updateLiveUi({ phys, eye, stress, fatigue, affect, elapsed }) {
  const tag = timeTag(elapsed);
  els.warmup.classList.remove("visible");
  if (phys.warming) {
    els.hrDisplay.textContent = phys.hr != null ? phys.hr.toFixed(0) : "--";
    const sec = Math.max(0, 2.5 * (1 - Math.min(1, phys.progress || 0)));
    els.statusLine.textContent = `信号建立中 · 约 ${sec.toFixed(1)} 秒 · 保持静止`;
  } else {
    els.hrDisplay.textContent = phys.hr != null ? phys.hr.toFixed(0) : "--";
    const sqiTxt = phys.sqi != null ? phys.sqi.toFixed(2) : "--";
    if (phys.motion) els.statusLine.textContent = `${tag} · 检测到晃动，该片段已剔除`;
    else if (!phys.accepted) els.statusLine.textContent = `${tag} · 信号偏弱 (SQI ${sqiTxt}) · 改善光线`;
    else els.statusLine.textContent = `${tag} · SQI ${sqiTxt}`;
  }

  els.sqiValue.textContent = phys.sqi != null ? phys.sqi.toFixed(2) : "--";
  els.blinkValue.textContent = eye.rate != null ? String(eye.rate) : "--";
  els.rrValue.textContent = phys.rr != null ? phys.rr.toFixed(1) : "--";
  renderRmssd(phys.hrvLevel, { done: false });
  renderLabels({ stress, fatigue, affect });
}

function renderLabels({ stress, fatigue, affect }) {
  els.stressValue.textContent = labelZh(stress.level);
  els.stressHint.textContent = stress.detail;
  els.fatigueValue.textContent = labelZh(fatigue.level);
  els.fatigueHint.textContent = fatigue.detail;
  els.affectValue.textContent = affect.label;
  els.affectHint.textContent = affect.detail;
}

/** Robust median: drop points beyond ~3 MAD (min ±5 BPM) before taking the median. */
function robustMedian(values, minBand) {
  const m = median(values);
  if (m == null) return null;
  const mad = median(values.map((v) => Math.abs(v - m)));
  const band = Math.max(minBand, 3 * 1.4826 * mad);
  return median(values.filter((v) => Math.abs(v - m) <= band));
}

function finish({ early = false } = {}) {
  if (!running) return;
  measurementDone = true;
  els.warmup.classList.remove("visible");
  drawHrChart(els.hrChart, rppg.hrHistory);

  const valid = session.hrs.length;
  const seconds = Math.min(session.durationSec, Math.max(0, performance.now()/1000-session.startT));
  const usable = Math.min(seconds, session.usable);
  const coverage = seconds > 0 ? usable / seconds : 0;
  els.qualityGuide.textContent = `心率可用约 ${usable.toFixed(1)} / ${seconds.toFixed(1)} 秒（含预热与离镜时间）。`;
  els.cueHint.textContent = '测量已结束 · ' + els.cueHint.textContent;
  function record() {
    const stored = saveHistory({ ...lastResult, seconds, usable, adaptive: rppg.adaptiveRegions });
    showHistory();
    if (!stored) els.qualityGuide.textContent += ' 本机历史保存失败。';
  }
  if (valid < MIN_VALID_ESTIMATES) {
    els.hrDisplay.textContent = "--";
    els.hrUnit.textContent = "心率 BPM · 未得出结果";
    els.statusLine.textContent = early
      ? "已提前停止，有效数据不足。请完整测量一次。"
      : "有效数据不足 · 请改善正面光线、保持静止后重测。";
    const hrvLevel = rppg.variabilityNow()?.level ?? null;
    const eyeEarly = session.lastGoodEye ?? session.lastEye ?? { rate: blink.rate, perclos: blink.perclos };
    const sqiEarly = median(session.sqis);
    if (sqiEarly != null) els.sqiValue.textContent = Number(sqiEarly).toFixed(2);
    els.blinkValue.textContent = eyeEarly.rate != null ? String(eyeEarly.rate) : "--";
    const rrEarly = session.rrs.length ? robustMedian(session.rrs, 3) : null;
    els.rrValue.textContent = rrEarly != null ? Number(rrEarly).toFixed(1) : "--";
    renderRmssd(hrvLevel, { done: true });
    renderLabels({
      stress: stressLabel({ hr: null, hrvLevel, sqi: sqiEarly, rest: awake }),
      fatigue: fatigueLabel({ blinkRate: eyeEarly.rate, perclos: eyeEarly.perclos, awake }),
      affect: { label: dominantLabel(session.affects) ?? "—", detail: "出现最多的一类，不是逐帧更准" },
    });
    offerSave({ hr: null, sqi: sqiEarly, hrvLevel });
    record();
    return;
  }

  const long = rppg.sessionReading() ?? rppg.sessionReading({ relax: true });
  const useLong = long != null && long.sqi >= 0.25;
  const hr = useLong ? long.hr : robustMedian(session.hrs, 5);
  const sqi = useLong ? long.sqi : median(session.sqis);
  const rr =
    long?.rr ??
    (session.rrs.length ? robustMedian(session.rrs, 3) : null) ??
    rppg.estimate(performance.now() / 1000).rr;
  const hrvLevel = long?.hrvLevel ?? rppg.variabilityNow()?.level ?? null;
  const eye = session.lastGoodEye ?? session.lastEye ?? {
    rate: blink.rate,
    perclos: blink.perclos,
  };
  const affectLabel = dominantLabel(session.affects);

  if (hr == null) {
    els.hrDisplay.textContent = "--";
    els.hrUnit.textContent = "心率 BPM · 未得出结果";
    els.statusLine.textContent = "有效数据不足 · 请改善正面光线、保持静止后重测。";
    if (sqi != null) els.sqiValue.textContent = Number(sqi).toFixed(2);
    els.blinkValue.textContent = eye.rate != null ? String(eye.rate) : "--";
    els.rrValue.textContent = rr != null ? Number(rr).toFixed(1) : "--";
    renderRmssd(hrvLevel, { done: true });
    offerSave({ hr: null, sqi, hrvLevel });
    record();
    return;
  }

  els.hrDisplay.textContent = hr.toFixed(1);
  els.hrUnit.textContent = "心率 BPM · 本次结果";
  const covPct = Math.round(coverage * 100);
  const quality = coverage >= 0.7 && sqi >= 0.5 ? "良好" : coverage >= 0.4 ? "一般" : "偏低";
  const restNote = awake?.hr == null ? " · 若这次清醒安静，可存为对照" : "";
  els.statusLine.textContent =
    `${early ? "已提前结束" : "测量完成"} · 有效片段 ${covPct}% · 信号质量${quality}` +
    (quality === "偏低" ? " · 建议重测" : "") +
    restNote;

  els.sqiValue.textContent = sqi != null ? Number(sqi).toFixed(2) : "--";
  els.blinkValue.textContent = eye.rate != null ? String(eye.rate) : "--";
  els.rrValue.textContent = rr != null ? Number(rr).toFixed(1) : "--";
  renderRmssd(hrvLevel, { done: true });
  els.fpsValue.textContent = session.fps != null ? String(session.fps) : els.fpsValue.textContent;
  lastResult = {
    hr,
    sqi,
    hrvLevel,
    blinkRate: eye.rate ?? null,
    perclos: eye.perclos ?? null,
    affectLabel: affectLabel ?? "—",
  };
  els.saveRestBtn.disabled = (sqi < 0.5 || coverage < 0.4) && eye.rate == null;
  lastResult.pulseQualified = sqi >= 0.5 && coverage >= 0.4;
  record();
  renderLabels({
    stress: stressLabel({ hr, hrvLevel, sqi, rest: awake }),
    fatigue: fatigueLabel({ blinkRate: eye.rate, perclos: eye.perclos, awake }),
    affect: { label: affectLabel ?? "—", detail: "出现最多的一类，不是逐帧更准" },
  });
}

const HRV_ZH = { low: "较低", moderate: "适中", high: "较高" };

function offerSave(partial) {
  const eye = session.lastGoodEye ?? session.lastEye ?? { rate: blink.rate, perclos: blink.perclos };
  if (partial.hr == null && eye.rate == null) return;
  lastResult = {
    hr: partial.hr ?? null,
    sqi: partial.sqi ?? null,
    hrvLevel: partial.hrvLevel ?? null,
    blinkRate: eye.rate ?? null,
    perclos: eye.perclos ?? null,
    affectLabel: dominantLabel(session.affects) ?? "—",
  };
  els.saveRestBtn.disabled = false;
  renderLabels({
    stress: stressLabel({
      hr: lastResult.hr,
      hrvLevel: lastResult.hrvLevel,
      sqi: lastResult.sqi,
      rest: awake,
    }),
    fatigue: fatigueLabel({
      blinkRate: lastResult.blinkRate,
      perclos: lastResult.perclos,
      awake,
    }),
    affect: { label: lastResult.affectLabel, detail: "出现最多的一类，不是逐帧更准" },
  });
}

function renderRmssd(level, { done }) {
  els.rmssdValue.textContent = HRV_ZH[level] || "--";
  if (level) els.rmssdHint.textContent = "这次摄像头上的相对高低 · 不是手环毫秒";
  else if (done) els.rmssdHint.textContent = "这段脉搏不够干净，没有给相对高低";
  else els.rmssdHint.textContent = "要 30 秒以上的干净脉搏";
}

function saveRest() {
  if (!lastResult) return;
  const saved = saveAwakeRest({ ...lastResult, hr: lastResult.pulseQualified ? lastResult.hr : null });
  if (!saved) {
    els.restLine.textContent = "保存失败，请检查浏览器的本地存储设置后重试。";
    return;
  }
  awake = saved;
  els.saveRestBtn.disabled = true;
  els.saveRestBtn.textContent = "已更新清醒对照";
  showRestLine();

}

function showRestLine() {
  if (!awake || (awake.hr == null && awake.blinkRate == null)) {
    els.restLine.textContent = "还没有清醒对照。测完后，在你觉得清醒、坐着不动时存一次。存在这台浏览器里。";
    return;
  }
  const parts = [];
  if (awake.hr != null) parts.push(`心率中位数 ${awake.hr.toFixed(0)} BPM（${awake.hrCount} 次，中间范围 ${awake.hrRange.map(Math.round).join("–")}）`);
  if (awake.blinkRate != null) parts.push(`眨眼中位数 ${awake.blinkRate}/分（${awake.eyeCount} 次，中间范围 ${awake.eyeRange.join("–")}）`);
  els.restLine.textContent = `清醒对照（存在这台浏览器里）：${parts.join(" · ")}`;
}

function showHistory() {
  const rows = loadHistory().reverse();
  els.sessionHistory.replaceChildren();
  for (const row of rows) {
    const item = document.createElement('li');
    const hr = Number.isFinite(row.hr) ? Math.round(row.hr) + ' BPM' : '无有效心率';
    item.textContent = `${new Date(row.savedAt).toLocaleString()} · ${hr} · 可用 ${Math.round(row.usable)} / ${Math.round(row.seconds)} 秒 · ${row.adaptive ? '实验三区' : '固定权重'}`;
    els.sessionHistory.append(item);
  }
  if (!rows.length) els.sessionHistory.textContent = '暂无测量记录';
}

function labelZh(level) {
  const map = {
    warming_up: "预热中",
    needs_rest: "无对照",
    needs_baseline: "无基线",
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

function updatePosture(video, nowMs) {
  if (!poseLandmarker) return;
  try {
    const pose = poseLandmarker.detectForVideo(video, nowMs);
    posePoints = poseFilter.update(pose.landmarks, nowMs / 1000, video.videoWidth / video.videoHeight);
    const state = posture.update(posePoints, nowMs / 1000, video.videoWidth, video.videoHeight);
    poseState = state;
    postureValue.textContent = state.label;
    const visible = posePoints ? [13,14,15,16].filter(i => posePoints[i]).length : 0;
    postureHint.textContent = state.detail + (posePoints ? ` · 上肢关键点 ${visible}/4（缺失部位不连线）` : ' · 未锁定清晰主体，请居中并露出双肩');
    postureValue.style.color = state.alert ? "#b45309" : "";
  } catch (err) {
    posePoints = null;
    poseState = {};
    posture.update(null, nowMs / 1000, video.videoWidth, video.videoHeight);
    postureValue.textContent = "检测暂不可用";
    postureHint.textContent = "请重新开始测量";
    postureValue.style.color = "";
  }
}

function drawPosturePreview() {
  const canvas = els.postureOverlay;
  const ctx = postureCtx;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!posePoints) return;
  const w = els.video.videoWidth, h = els.video.videoHeight;
  const scale = Math.min(canvas.width / w, canvas.height / h);
  const ox = (canvas.width - w * scale) / 2, oy = (canvas.height - h * scale) / 2;
  const point = i => { const p = posePoints[i]; return p && p.visibility >= 0.75 && p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1 && Number.isFinite(p.x) && Number.isFinite(p.y) ? {x: ox+p.x*w*scale,y:oy+p.y*h*scale} : null; };
  const issues = poseState.issues ?? [];
  const drawLine = (a,b,color,width=2.5) => { if (!a || !b) return; ctx.strokeStyle=color; ctx.lineWidth=width; ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.stroke(); };
  const good = "#65e5bf", bad = "#ffae62";
  for (const [a,b] of [[11,23],[12,24],[23,24],[11,13],[13,15],[12,14],[14,16]]) drawLine(point(a),point(b),good);
  drawLine(point(11),point(12),issues.includes('shoulders') ? bad : good);
  const left=point(11), right=point(12), nose=point(0);
  if(left && right) {
    const mid={x:(left.x+right.x)/2,y:(left.y+right.y)/2};
    // Shoulder midpoint is a visual neck reference, not a detected cervical joint.
    const headColor = issues.some(x=>x!=='shoulders') ? bad : good;
    const earLeft = point(7), earRight = point(8);
    const head = earLeft && earRight ? {x:(earLeft.x+earRight.x)/2,y:(earLeft.y+earRight.y)/2} : nose;
    const headWidth = 1.25;
    drawLine(head,mid,headColor,headWidth);
    drawLine(earLeft,earRight,headColor,headWidth);
    drawLine(earLeft,nose,headColor,headWidth);
    drawLine(earRight,nose,headColor,headWidth);
    ctx.fillStyle = headColor;
    ctx.beginPath(); ctx.arc(mid.x,mid.y,4,0,Math.PI*2); ctx.fill();
    ctx.setLineDash([6,6]); drawLine({x:mid.x,y:mid.y-100},{x:mid.x,y:mid.y+90},"#ffffff88",1); ctx.setLineDash([]);
  }
  for(const i of [0,7,8,11,12,13,14,15,16,23,24]) { const p=point(i); if(p){ctx.fillStyle=good;ctx.beginPath();ctx.arc(p.x,p.y,i===0||i===7||i===8?3:4,0,Math.PI*2);ctx.fill();} }
}
