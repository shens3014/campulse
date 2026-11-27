#!/usr/bin/env python3
"""Realtime fusion panel: shared camera → eye + gated/ungated HR, plus optional
fatigue / load / affect (--affect) / stress + respiration (--stress) states.

Research prototype only — not a medical device. Press q to quit.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_vendor = ROOT / ".vendor"
if _vendor.is_dir() and str(_vendor) not in sys.path:
    sys.path.insert(0, str(_vendor))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Realtime eye + rPPG fusion preview.")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--subject", default="self")
    p.add_argument("--config", type=Path, default=None, help="EyeConfig JSON")
    p.add_argument("--fusion-config", type=Path, default=None, help="FusionConfig JSON")
    p.add_argument("--model", default=None, help="open-rppg model name override")
    p.add_argument("--experimental", action="store_true")
    p.add_argument("--no-gaze-model", action="store_true")
    p.add_argument("--no-gating", action="store_true", help="Show only ungated HR")
    p.add_argument("--no-fatigue", action="store_true", help="Disable A2 fatigue index")
    p.add_argument(
        "--no-personal-fatigue",
        action="store_true",
        help="Force rule_v1 even if personal fatigue model exists",
    )
    p.add_argument("--no-load", action="store_true", help="Disable A4 engagement/load")
    p.add_argument("--affect", action="store_true", help="Enable A9 affect (blendshapes)")
    p.add_argument("--affect-classifier", type=Path, default=None, help="Optional ONNX classifier")
    p.add_argument("--save-affect-frames", action="store_true", help="Write affect_frames.csv")
    p.add_argument(
        "--stress",
        action="store_true",
        help="Enable A10 stress index (research prototype; not diagnostic)",
    )
    p.add_argument("--kss-interval", type=float, default=None, help="KSS prompt interval (s)")
    p.add_argument("--no-record", action="store_true", help="Do not write session files")
    p.add_argument("--save-video", action="store_true")
    p.add_argument(
        "--setup",
        action="store_true",
        help="Run the 8s picture check before recording (s skip, q abort)",
    )
    p.add_argument(
        "--recovery",
        action="store_true",
        help="After you press r, time how long HR takes to return to the minute before the last minute",
    )
    return p.parse_args()


def _git_rev() -> str | None:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return None


def _draw_panel(
    frame_bgr: np.ndarray,
    *,
    state,
    hr: float | None,
    sqi: float | None,
    hr_raw: float | None,
    coverage: float | None,
    method: str | None,
    gating: bool,
    fatigue=None,
    load=None,
    affect=None,
    affect_frame=None,
    stress=None,
    physio_feats: dict | None = None,
    rr_reasons: list | None = None,
    kss_prompt: bool = False,
    sam_prompt: bool = False,
    sam_stress_prompt: bool = False,
    recovery_line: str | None = None,
    rppg_stats: dict,
    warmup: bool,
    pose_drift: bool,
    experimental: bool,
    latency_warn: bool,
) -> np.ndarray:
    import cv2

    from eye.overlay import draw_frame_overlay

    vis = draw_frame_overlay(
        frame_bgr,
        state,
        warmup=warmup,
        experimental=experimental,
        pose_drift=pose_drift,
    )
    h, w = vis.shape[:2]
    panel_w = min(340, max(220, w // 3))
    canvas = np.zeros((h, w + panel_w, 3), dtype=np.uint8)
    canvas[:, :w] = vis
    canvas[:, w:] = (30, 30, 30)

    def put(y: int, text: str, color=(220, 220, 220), scale=0.55):
        cv2.putText(canvas, text, (w + 12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    put(28, "Fusion F3 (local)", (180, 220, 255), 0.6)
    put(56, "NOT a medical device", (120, 120, 200), 0.45)
    label = "HR (gated)" if gating else "HR (ungated)"
    hr_txt = f"{hr:.1f} bpm" if hr is not None else "warming up"
    put(100, f"{label}: {hr_txt}", (0, 220, 120) if hr else (180, 180, 180), 0.65)
    if gating and hr_raw is not None:
        put(128, f"HR raw: {hr_raw:.1f}")
        y0 = 156
    else:
        y0 = 128
    sqi_txt = f"{sqi:.2f}" if sqi is not None else "n/a"
    put(y0, f"SQI: {sqi_txt}")
    y0 += 28
    if coverage is not None:
        put(y0, f"coverage: {coverage:.2f}")
        y0 += 28
    if method:
        put(y0, f"method: {method}")
        y0 += 28
    fill = rppg_stats.get("fill_ratio")
    if fill is not None:
        put(y0, f"rPPG fill: {100 * fill:.1f}%")
        y0 += 28
    lat = rppg_stats.get("latency", 0.0)
    put(y0, f"rPPG latency: {lat:.2f}s", (0, 100, 255) if latency_warn else (220, 220, 220))
    y0 += 28
    if latency_warn:
        put(y0, "rPPG lagging", (0, 100, 255))
        y0 += 28
    blink = state.blink
    put(y0 + 10, f"blink/min: {blink.blink_rate_per_min or 0:.1f}")
    put(y0 + 38, f"PERCLOS: {blink.perclos if blink.perclos is not None else float('nan'):.2f}")
    put(y0 + 66, f"dir: {state.gaze.direction}")
    # Distance readout temporarily disabled at startup.
    # if state.extras and state.extras.distance_cm is not None:
    #     put(y0 + 94, f"dist ~ {state.extras.distance_cm:.0f} cm")
    fy = y0 + 122
    if physio_feats:
        br = physio_feats.get("breathing_rate")
        pnn = physio_feats.get("pnn50")
        lfhf = physio_feats.get("lf_hf")
        br_txt = "n/a" if br is None else f"{br:.1f}/min"
        pnn_txt = "n/a" if pnn is None else f"{100.0 * pnn:.0f}%"
        lf_txt = "n/a" if lfhf is None else f"{lfhf:.2f}"
        put(fy, f"RR est: {br_txt}", (180, 200, 220) if br is not None else (120, 120, 120), 0.5)
        put(fy + 24, f"pNN50: {pnn_txt}  LF/HF*: {lf_txt}", (160, 160, 180), 0.45)
        fy += 48
        if br is None and rr_reasons:
            put(fy, f"  rr: {','.join(rr_reasons[:2])}", (100, 100, 120), 0.4)
            fy += 20
    if fatigue is not None:
        level = fatigue.level
        color = {
            "normal": (0, 220, 120),
            "mild": (0, 200, 255),
            "marked": (0, 140, 255),
            "warming_up": (160, 160, 160),
            "insufficient": (160, 160, 160),
        }.get(level, (200, 200, 200))
        if getattr(fatigue, "scale", "z") == "kss" and fatigue.value is not None:
            fi = f"KSS={fatigue.value:.1f}"
        else:
            fi = "n/a" if fatigue.value is None else f"FI={fatigue.value:.2f}"
        model_tag = getattr(fatigue, "model", "rule_v1")
        short = "personal" if "ridge" in model_tag else "rule"
        put(fy, f"fatigue: {level} {fi} [{short}]", color, 0.55)
        if fatigue.contributors:
            top = ",".join(n for n, _ in fatigue.contributors[:2])
            put(fy + 26, f"  top: {top}", (180, 180, 180), 0.45)
            fy += 26
    if load is not None:
        ez = "n/a" if load.engagement_z is None else f"{load.engagement_z:.2f}"
        lz = "n/a" if load.load_z is None else f"{load.load_z:.2f}"
        put(fy + 28, f"E={ez} L={lz}", (200, 200, 180), 0.55)
        put(fy + 54, f"load: {load.label}", (200, 200, 180), 0.55)
        fy += 54
    if affect is not None:
        vz = "n/a" if affect.display_valence is None else f"{affect.display_valence:.2f}"
        az = "n/a" if affect.display_arousal is None else f"{affect.display_arousal:.2f}"
        color = (180, 200, 220) if affect.confidence >= 0.3 else (120, 120, 120)
        put(fy + 28, f"V={vz} A={az}", color, 0.55)
        put(fy + 54, f"affect: {affect.label} ({affect.confidence:.2f})", color, 0.5)
        fy += 54
        if affect_frame is not None and affect_frame.au.act is not None:
            # Draw a few key AU bars
            from affect.au_map import AU_INDEX

            yb = fy + 70
            for name in ("AU12", "AU4", "AU6", "AU15"):
                v = affect_frame.au.act[AU_INDEX[name]]
                if not np.isfinite(v):
                    continue
                bar_w = int(max(0.0, min(1.0, float(v))) * 120)
                cv2.rectangle(canvas, (w + 12, yb - 10), (w + 12 + bar_w, yb), (80, 180, 120), -1)
                put(yb, f"{name}", (180, 180, 180), 0.4)
                yb += 18
    if stress is not None:
        level = stress.level
        color = {
            "low": (0, 220, 120),
            "elevated": (0, 200, 255),
            "high": (0, 140, 255),
            "fatigue_dominant": (160, 160, 160),
            "warming_up": (160, 160, 160),
            "insufficient": (160, 160, 160),
            "away": (160, 160, 160),
            "talking": (160, 160, 160),
        }.get(level, (200, 200, 200))
        if stress.confidence < 0.3 and level in ("low", "elevated", "high"):
            color = (120, 120, 120)
        s_txt = "n/a" if stress.value is None else f"{stress.value:.2f}"
        put(fy + 28, f"stress: {level} S={s_txt}", color, 0.55)
        put(fy + 52, f"  conf={stress.confidence:.2f} (relative, not diagnostic)", (140, 140, 160), 0.4)
        if stress.contributors:
            top = ",".join(f"{n}:{c:+.1f}" for n, c in stress.contributors[:3])
            put(fy + 72, f"  top: {top}", (180, 180, 180), 0.4)
            fy += 72
        else:
            fy += 52
    if kss_prompt:
        put(h - 56, "KSS 1-9 then Enter (0 skip)", (0, 200, 255), 0.5)
    if sam_prompt:
        put(h - 56, "SAM: V then A digits 1-9 (0 skip)", (0, 200, 255), 0.5)
    if sam_stress_prompt:
        put(h - 56, "SAM-stress 1-9 (0 skip) — relative self-report", (0, 200, 255), 0.5)
    if recovery_line:
        put(h - 88, recovery_line, (200, 220, 200), 0.45)
    hint = "q quit  m mark  e SAM  p stress"
    if recovery_line is not None:
        hint += "  r rest"
    put(h - 24, hint, (140, 140, 140), 0.45)
    return canvas


def main() -> int:
    args = parse_args()
    import cv2

    from eye.calibration import GazeModel
    from eye.config import EyeConfig
    from eye.paths import gaze_model_path, landmarker_model_path
    from eye.summary import write_frames_csv, write_summary_json
    from eye.tracker import EyeTracker
    from apps.ui.notify import notify
    from fusion.artifacts import artifact_intervals, write_mask_csv
    from fusion.baseline import PersonalBaseline
    from fusion.capture import CaptureHub
    from fusion.config import FusionConfig
    from fusion.gated_hr import GatedHRTracker
    from fusion.io import bvp_csv_writer, write_hr_windows_csv
    from fusion.labels import LabelStore
    from fusion.motion import compute_motion
    from fusion.paths import new_session_dir
    from fusion.rppg_stream import RppgStream
    from affect.classifier import ExpressionClassifier
    from affect.model import PersonalAffectModel
    from affect.neutral import NeutralModel
    from affect.paths import affect_model_path, neutral_model_path
    from affect.summary import write_affect_events_csv, write_affect_frames_csv
    from affect.tracker import AffectTracker
    from affect.types import AffectContext
    from fusion.states.affect import AffectStateModel
    from fusion.model_fatigue import PersonalFatigueModel
    from fusion.paths import fatigue_model_path
    from fusion.states.fatigue import FatigueModel
    from fusion.states.load import LoadModel
    from fusion.states.recovery import RecoveryPoint, RecoveryTracker, recovery_panel_text
    from fusion.states.stress import StressContext, StressModel
    from fusion.timeline import Timeline
    from fusion.types import TimelineEvent
    from fusion.windows import WindowFeatureEngine

    eye_cfg = EyeConfig.load(args.config) if args.config else EyeConfig()
    eye_cfg.experimental = bool(args.experimental)
    fusion_cfg = FusionConfig.load(args.fusion_config) if args.fusion_config else FusionConfig()
    if args.model:
        fusion_cfg.rppg.model_name = args.model
    if args.kss_interval is not None:
        fusion_cfg.fatigue.kss_interval_s = float(args.kss_interval)
    use_gating = not args.no_gating
    use_fatigue = not args.no_fatigue
    use_load = not args.no_load
    use_affect = bool(args.affect)
    use_stress = bool(args.stress)
    use_recovery = bool(args.recovery)
    if use_affect:
        eye_cfg.output_blendshapes = True

    if not landmarker_model_path().is_file():
        print(f"Missing landmarker model: {landmarker_model_path()}", file=sys.stderr)
        return 1

    gaze_model = None
    gpath = gaze_model_path(args.subject)
    if not args.no_gaze_model and gpath.is_file():
        gaze_model = GazeModel.load(gpath)
        print(f"Loaded gaze model: {gpath}")

    setup_skipped = False
    if args.setup:
        from fusion.setup_gate import run_setup_gate

        gate = run_setup_gate(args.camera, args.subject, config=fusion_cfg.setup)
        if gate == "abort":
            print("开测检查已退出，没有写会话。")
            return 0
        if gate in ("unavailable", "camera"):
            return 1
        setup_skipped = gate == "skipped"
    session_dir = None if args.no_record else new_session_dir(args.subject, "fusion")
    if session_dir:
        print(f"Session dir: {session_dir}")

    print(
        "Starting CaptureHub + RppgStream. "
        "Grant Camera permission if prompted. Press q to quit."
    )
    print(
        f"Gating: {'ON' if use_gating else 'OFF'}  "
        f"Fatigue: {'ON' if use_fatigue else 'OFF'}  "
        f"Load: {'ON' if use_load else 'OFF'}  "
        f"Affect: {'ON' if use_affect else 'OFF'}  "
        f"Stress: {'ON' if use_stress else 'OFF'}"
    )
    if use_stress:
        print(
            "Stress: research prototype — relative self-awareness only; "
            "NOT a medical device / not anxiety or depression diagnosis."
        )
    if use_fatigue or use_load or use_affect or use_stress:
        print(
            "基线段约 3 分钟：请自然看屏幕、放松。"
            "之后按 1–9 可填 KSS；e 填 SAM；p 填 SAM-stress。"
        )

    hub = CaptureHub(args.camera, fusion_cfg)
    rppg_q = hub.subscribe_all_frames()
    stream = RppgStream(config=fusion_cfg)
    stream.attach_queue(rppg_q)
    timeline = Timeline(fusion_cfg)
    hr_tracker = GatedHRTracker(fusion_cfg)
    win_engine = WindowFeatureEngine(fusion_cfg)
    baseline = PersonalBaseline.load(args.subject, config=fusion_cfg)
    personal_fatigue = None
    fpath = fatigue_model_path(args.subject)
    if use_fatigue and fpath.is_file() and not args.no_personal_fatigue:
        try:
            personal_fatigue = PersonalFatigueModel.load(fpath)
            print(
                f"Loaded personal fatigue model enabled={personal_fatigue.enabled} "
                f"cv={personal_fatigue.cv_spearman}"
            )
        except Exception as exc:
            print(f"Personal fatigue model load failed: {exc}")
            personal_fatigue = None
    fatigue_model = FatigueModel(fusion_cfg, personal=personal_fatigue)
    load_model = LoadModel(fusion_cfg)
    affect_tracker = None
    affect_model = None
    personal_affect = None
    current_affect = None
    current_affect_frame = None
    affect_frames_rec: list = []
    sam_prompt = False
    sam_stage = None  # None | 'v' | 'a'
    sam_v = None
    if use_affect:
        npath = neutral_model_path(args.subject)
        neutral = NeutralModel.load(npath, fusion_cfg.affect) if npath.is_file() else NeutralModel(args.subject, fusion_cfg.affect)
        if not npath.is_file():
            print("Affect: no neutral calibration — using online fit (run affect_calibrate.py).")
        classifier = None
        if args.affect_classifier is not None:
            classifier = ExpressionClassifier(args.affect_classifier)
            fusion_cfg.affect.classifier_enabled = True
        apath = affect_model_path(args.subject)
        if apath.is_file():
            personal_affect = PersonalAffectModel.load(apath)
            print(f"Loaded personal affect model enabled={personal_affect.enabled}")
        affect_tracker = AffectTracker(
            fusion_cfg.affect,
            neutral=neutral,
            classifier=classifier,
            subject_id=args.subject,
        )
        affect_model = AffectStateModel(fusion_cfg, personal=personal_affect)
    stress_model = StressModel(fusion_cfg) if use_stress else None
    recovery_tracker = RecoveryTracker(fusion_cfg.recovery) if use_recovery else None
    recovery_line = "按 r 标记休息开始" if use_recovery else None
    current_stress = None
    sam_stress_prompt = False
    labels = LabelStore()
    if session_dir is not None:
        labels.attach(session_dir / "labels.jsonl")
    hr_rows: list[dict] = []
    window_rows: list[dict] = []
    current_fatigue = None
    current_physio: dict = {}
    current_rr_reasons: list = []
    current_load = None
    kss_prompt = False
    kss_buf = ""
    marked_notified = False

    def on_exposure(t_abs: float, prev: float, new: float) -> None:
        timeline.add_event(
            TimelineEvent(
                t=timeline.rel(t_abs),
                kind="exposure",
                payload={"prev": prev, "new": new},
            )
        )

    hub.on_exposure_jump(on_exposure)

    current_hr = None
    current_sqi = None
    current_hr_raw = None
    current_cov = None
    current_method = None
    last_hr_t = 0.0
    writer = None
    eye_frames = []
    t_start = time.monotonic()

    try:
        hub.start()
        for _ in range(200):
            item = hub.latest_for_eye()
            if item is not None:
                _, t_abs0 = item
                timeline.set_t0(t_abs0)
                stream.session_t0 = t_abs0
                break
            time.sleep(0.01)
        else:
            print("No camera frames.", file=sys.stderr)
            return 1

        stream.start(session_t0=timeline.t0)
        baseline.start_session(0.0)

        bvp_path = session_dir / "bvp.csv" if session_dir is not None else None
        with (
            EyeTracker(
                eye_cfg,
                gaze_model=gaze_model,
                subject_id=args.subject,
                source=f"camera:{args.camera}",
            ) as tracker,
            bvp_csv_writer(bvp_path) as append_bvp,
        ):
            while True:
                item = hub.latest_for_eye()
                if item is None:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    time.sleep(0.001)
                    continue
                rgb, t_abs = item
                state = tracker.process(rgb, t_abs)
                timeline.add_eye(state, state.extras)
                if use_affect and affect_tracker is not None:
                    current_affect_frame = affect_tracker.process(
                        tracker.last_landmarks, state, t_abs, frame_rgb=rgb
                    )
                    timeline.add_affect(current_affect_frame)
                    if args.save_affect_frames:
                        affect_frames_rec.append(current_affect_frame)
                if state.blink.last_event is not None:
                    ev = state.blink.last_event
                    timeline.add_event(
                        TimelineEvent(
                            t=ev.t_end,
                            kind="blink",
                            payload={
                                "t_start": ev.t_start,
                                "t_end": ev.t_end,
                                "duration_s": ev.duration_s,
                                "kind": ev.kind,
                                "min_openness": ev.min_openness,
                                "opening_s": ev.opening_s,
                            },
                        )
                    )
                    if use_fatigue:
                        ms = fatigue_model.check_microsleep(
                            [
                                {
                                    "duration_s": ev.duration_s,
                                    "t_end": ev.t_end,
                                    "kind": ev.kind,
                                }
                            ],
                            timeline.rel(t_abs),
                        )
                        if ms is not None:
                            labels.add_alert(
                                ms.t,
                                "microsleep",
                                {"closure_s": ms.closure_s},
                            )
                            notify(
                                "疲劳提示",
                                f"检测到较长闭眼 {ms.closure_s:.1f}s（自我觉察，非安全判定）",
                            )
                eye_frames.append(state)

                chunk = stream.pull_bvp()
                if chunk is not None:
                    timeline.add_bvp(chunk)
                    append_bvp(chunk)

                now = time.monotonic()
                te = timeline.rel(t_abs)
                if now - last_hr_t >= fusion_cfg.rppg.pull_interval_s:
                    if use_gating and timeline.n_eye >= 10 and timeline.n_bvp >= 60:
                        eye_win = timeline.eye_slice(max(0.0, te - 15.0), te + 1e-3)
                        bvp_win = timeline.bvp_slice(
                            max(0.0, te - fusion_cfg.gating.hr_window_s), te + 1e-3
                        )
                        blink_evs = [
                            e for e in timeline.events if e.kind == "blink" and e.t <= te
                        ]
                        expo_evs = [
                            e for e in timeline.events if e.kind == "exposure" and e.t <= te
                        ]
                        report = artifact_intervals(
                            eye_win,
                            config=fusion_cfg,
                            blink_events=blink_evs,
                            timeline_events=expo_evs,
                        )
                        g = hr_tracker.estimate(bvp_win, report.mask, t_end=te)
                        current_hr = g.hr
                        current_sqi = g.sqi
                        current_hr_raw = g.hr_raw
                        current_cov = g.coverage
                        current_method = g.method
                        hr_rows.append(
                            {
                                "t": f"{te:.3f}",
                                "hr_raw": "" if g.hr_raw is None else f"{g.hr_raw:.3f}",
                                "sqi_raw": "" if g.sqi_raw is None else f"{g.sqi_raw:.4f}",
                                "hr_gated": "" if g.hr is None else f"{g.hr:.3f}",
                                "sqi_gated": "" if g.sqi is None else f"{g.sqi:.4f}",
                                "coverage": f"{g.coverage:.4f}",
                                "method": g.method,
                                "rmssd": "",
                                "sdnn": "",
                                "n_clean_ibi": "",
                            }
                        )
                    else:
                        result = stream.hr()
                        if result:
                            if result.get("hr") is not None:
                                current_hr = result["hr"]
                                current_hr_raw = result["hr"]
                            current_sqi = result.get("SQI", result.get("sqi"))
                            current_cov = None
                            current_method = "ungated"
                    last_hr_t = now

                # Window features + fatigue/load/affect every step_s
                if timeline.n_eye >= 30:
                    feats = win_engine.step(timeline, te)
                    if feats is not None:
                        baseline.observe(feats)
                        row = feats.to_flat()
                        current_physio = {
                            "breathing_rate": feats.get("breathing_rate"),
                            "pnn50": feats.get("pnn50"),
                            "lf_hf": feats.get("lf_hf"),
                            "rmssd": feats.get("rmssd"),
                            "sdnn": feats.get("sdnn"),
                        }
                        current_rr_reasons = list(getattr(win_engine, "_last_rr_reasons", []) or [])
                        if use_fatigue:
                            current_fatigue = fatigue_model.estimate(feats, baseline)
                            row["fatigue_value"] = current_fatigue.value
                            row["fatigue_level"] = current_fatigue.level
                            row["fatigue_conf"] = current_fatigue.confidence
                            row["fatigue_model"] = current_fatigue.model
                            row["fatigue_scale"] = current_fatigue.scale
                            if fatigue_model._last_rule_fi is not None:
                                row["fatigue_fi"] = fatigue_model._last_rule_fi
                            if current_fatigue.scale == "kss" and current_fatigue.value is not None:
                                row["fatigue_kss"] = current_fatigue.value
                            elif fatigue_model._last_rule_fi is not None:
                                from fusion.model_fatigue import fi_to_kss

                                row["fatigue_kss"] = fi_to_kss(fatigue_model._last_rule_fi)
                            if (
                                current_fatigue.level == "marked"
                                and not marked_notified
                            ):
                                marked_notified = True
                                labels.add_alert(te, "fatigue_marked", {})
                                notify("疲劳提示", "可以考虑休息一下（自我觉察，非诊断）")
                            kss_prompt = labels.maybe_prompt_kss(
                                te, fusion_cfg.fatigue.kss_interval_s
                            )
                            labels.skip_kss_if_timeout(
                                te, fusion_cfg.fatigue.kss_timeout_s
                            )
                        if use_load:
                            current_load = load_model.estimate(
                                feats,
                                baseline,
                                face_present=state.quality.valid,
                            )
                            row["engagement_z"] = current_load.engagement_z
                            row["load_z"] = current_load.load_z
                            row["load_label"] = current_load.label
                            row["load_conf"] = current_load.load_conf
                        if use_affect and affect_model is not None:
                            ctx = AffectContext(
                                fatigue_level=None
                                if current_fatigue is None
                                else current_fatigue.level,
                                engagement_z=None
                                if current_load is None
                                else current_load.engagement_z,
                                load_label=None if current_load is None else current_load.label,
                                face_present=state.quality.valid,
                                experimental=eye_cfg.experimental,
                            )
                            current_affect = affect_model.estimate(
                                feats, baseline, context=ctx
                            )
                            row["valence_z"] = current_affect.valence_z
                            row["arousal_z"] = current_affect.arousal_z
                            row["affect_label"] = current_affect.label
                            row["affect_conf"] = current_affect.confidence
                            row["affect_model"] = current_affect.model
                            if not sam_prompt:
                                sam_prompt = labels.maybe_prompt_sam(
                                    te, fusion_cfg.affect.sam_interval_s
                                )
                            labels.skip_sam_if_timeout(
                                te, fusion_cfg.affect.sam_timeout_s
                            )
                        if use_stress and stress_model is not None:
                            sctx = StressContext(
                                face_present=state.quality.valid,
                                task_segment=None,
                                fatigue_level=None
                                if current_fatigue is None
                                else current_fatigue.level,
                                load_label=None if current_load is None else current_load.label,
                                engagement_z=None
                                if current_load is None
                                else current_load.engagement_z,
                                load_z=None if current_load is None else current_load.load_z,
                                affect_label=None
                                if current_affect is None
                                else current_affect.label,
                                valence_z=None
                                if current_affect is None
                                else current_affect.valence_z,
                                arousal_z=None
                                if current_affect is None
                                else current_affect.arousal_z,
                                affect_enabled=use_affect,
                            )
                            current_stress = stress_model.estimate(
                                feats, baseline, context=sctx
                            )
                            row["stress_z"] = current_stress.value
                            row["stress_level"] = current_stress.level
                            row["stress_conf"] = current_stress.confidence
                            row["stress_top3"] = json.dumps(
                                [[n, c] for n, c in current_stress.contributors[:3]]
                            )
                            row["stress_model"] = current_stress.model
                            if not sam_stress_prompt:
                                sam_stress_prompt = labels.maybe_prompt_sam_stress(
                                    te, fusion_cfg.stress.sam_stress_interval_s
                                )
                            labels.skip_sam_stress_if_timeout(
                                te, fusion_cfg.stress.sam_stress_timeout_s
                            )
                        if recovery_tracker is not None:
                            recovery_tracker.add(
                                RecoveryPoint(
                                    t=float(feats.t),
                                    hr=feats.get("hr_gated"),
                                    rmssd=feats.get("rmssd"),
                                    hr_cov=feats.coverage("hr_gated"),
                                    rmssd_cov=feats.coverage("rmssd"),
                                    speech_ratio=feats.get("speech_ratio"),
                                )
                            )
                            published = recovery_tracker.publish_fields()
                            if published:
                                row.update(published)
                            recovery_line = recovery_panel_text(recovery_tracker.estimate)
                        window_rows.append(row)

                stats = stream.stats()
                latency_warn = float(stats.get("latency", 0)) > fusion_cfg.rppg.latency_warn_s
                warmup = (now - t_start) < max(eye_cfg.warmup_s, fusion_cfg.baseline.baseline_s)
                frame_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                vis = _draw_panel(
                    frame_bgr,
                    state=state,
                    hr=current_hr,
                    sqi=current_sqi,
                    hr_raw=current_hr_raw,
                    coverage=current_cov,
                    method=current_method,
                    gating=use_gating,
                    fatigue=current_fatigue if use_fatigue else None,
                    load=current_load if use_load else None,
                    affect=current_affect if use_affect else None,
                    affect_frame=current_affect_frame if use_affect else None,
                    stress=current_stress if use_stress else None,
                    physio_feats=current_physio or None,
                    rr_reasons=current_rr_reasons or None,
                    kss_prompt=kss_prompt,
                    sam_prompt=sam_prompt,
                    sam_stress_prompt=sam_stress_prompt,
                    recovery_line=recovery_line,
                    rppg_stats=stats,
                    warmup=warmup,
                    pose_drift=tracker.pose_drift_alert,
                    experimental=eye_cfg.experimental,
                    latency_warn=latency_warn,
                )
                if args.save_video and session_dir is not None:
                    if writer is None:
                        hh, ww = vis.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                        writer = cv2.VideoWriter(
                            str(session_dir / "preview.avi"), fourcc, 30.0, (ww, hh)
                        )
                    if writer is not None:
                        writer.write(vis)

                cv2.imshow("Fusion realtime (local)", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("m"):
                    labels.add_manual(te, "mark")
                    print(f"manual mark @ {te:.1f}s")
                if key == ord("e") and use_affect:
                    sam_prompt = True
                    sam_stage = "v"
                    sam_v = None
                    labels._pending_sam_t = te
                if key == ord("r") and recovery_tracker is not None:
                    recovery_tracker.mark_rest_key(te)
                    labels.add_task(te, "recovery", phase="start")
                    recovery_line = recovery_panel_text(recovery_tracker.estimate)
                    print(f"recovery mark @ {te:.1f}s")
                if key == ord("p") and use_stress:
                    sam_stress_prompt = True
                    labels._pending_sam_stress_t = te
                if sam_stress_prompt and key and use_stress and not sam_prompt and not kss_prompt:
                    if key == ord("0"):
                        labels.resolve_sam_stress(te, None)
                        sam_stress_prompt = False
                    elif ord("1") <= key <= ord("9"):
                        dig = key - ord("0")
                        labels.resolve_sam_stress(te, dig)
                        print(f"SAM-stress={dig}")
                        sam_stress_prompt = False
                if sam_prompt and key and use_affect:
                    if key == ord("0"):
                        labels.resolve_sam(te, None, None)
                        sam_prompt = False
                        sam_stage = None
                    elif ord("1") <= key <= ord("9"):
                        digit = key - ord("0")
                        if sam_stage in (None, "v"):
                            sam_v = digit
                            sam_stage = "a"
                            print(f"SAM valence={digit}, enter arousal 1-9")
                        elif sam_stage == "a" and sam_v is not None:
                            labels.resolve_sam(te, sam_v, digit)
                            print(f"SAM V={sam_v} A={digit}")
                            sam_prompt = False
                            sam_stage = None
                            sam_v = None
                if kss_prompt and key:
                    if ord("1") <= key <= ord("9"):
                        kss_buf = chr(key)
                        ev = labels.resolve_kss(te, int(kss_buf))
                        if ev:
                            timeline.add_event(ev)
                            # calm KSS feeds cross-session baseline
                            if int(kss_buf) <= 3:
                                forced = win_engine.step(timeline, te, force=True)
                                if forced is not None:
                                    baseline.observe(forced, rest=True)
                            kss_prompt = False
                            kss_buf = ""
                            print(f"KSS={key - ord('0')}")
                    elif key == ord("0"):
                        labels.resolve_kss(te, None)
                        kss_prompt = False

            hub.stop()
            stats = stream.stats()
            tail = stream.stop(drain_bvp=True)
            if tail is not None:
                timeline.add_bvp(tail)
                append_bvp(tail)
            summary = tracker.summary()
    finally:
        stream.stop()
        hub.stop()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    print(
        f"rPPG stats: frames={stats.get('frames')} filled={stats.get('filled')} "
        f"fill_ratio={stats.get('fill_ratio', 0):.3f} latency={stats.get('latency', 0):.2f}s"
    )
    print(f"eye frames={len(eye_frames)} timeline_eye={timeline.n_eye} bvp={timeline.n_bvp}")

    if session_dir is not None and eye_frames:
        write_frames_csv(session_dir / "eye_frames.csv", eye_frames)
        write_summary_json(session_dir / "summary.json", summary)
        if use_gating and eye_frames:
            report = artifact_intervals(
                eye_frames,
                compute_motion(eye_frames, fusion_cfg),
                config=fusion_cfg,
                blink_events=[e for e in timeline.events if e.kind == "blink"],
                timeline_events=timeline.events,
            )
            write_mask_csv(session_dir / "mask.csv", report)
        if hr_rows:
            write_hr_windows_csv(session_dir / "hr_windows.csv", hr_rows)
        if window_rows:
            import csv

            cols = sorted({k for r in window_rows for k in r.keys()})
            # keep t first
            cols = ["t"] + [c for c in cols if c != "t"]
            with (session_dir / "windows.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in window_rows:
                    w.writerow({k: r.get(k, "") for k in cols})
        try:
            baseline.save()
        except Exception as exc:
            print(f"baseline save skipped: {exc}", file=sys.stderr)
        meta = {
            "git": _git_rev(),
            "subject_id": args.subject,
            "source": f"camera:{args.camera}",
            "eye_config": eye_cfg.to_dict(),
            "fusion_config": fusion_cfg.to_dict(),
            "rppg_stats": stats,
            "gaze_model": str(gpath) if gaze_model else None,
            "save_video": bool(args.save_video),
            "gating": use_gating,
            "fatigue": use_fatigue,
            "load": use_load,
            "affect": use_affect,
            "stress": use_stress,
            "recovery": use_recovery,
            "setup_skipped": setup_skipped,
            "schema": "fusion_session_v0_f3_a11",
            "disclaimer": (
                "research prototype, not a medical device; "
                "stress output is personal/relative self-awareness only — "
                "not anxiety or depression diagnosis"
            ),
            "env_notes": [
                "CaptureHub uses cv2 only; open-rppg import still loads PyAV (§17.3)",
                "Prefer a single OpenCV package (opencv-python XOR opencv-contrib-python)",
            ],
        }
        if use_affect and affect_tracker is not None:
            if args.save_affect_frames and affect_frames_rec:
                write_affect_frames_csv(session_dir / "affect_frames.csv", affect_frames_rec)
            write_affect_events_csv(
                session_dir / "affect_events.csv", affect_tracker.events.completed
            )
            meta["affect_summary"] = affect_tracker.summary()
        (session_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"Wrote session: {session_dir}")

    if current_hr is None and timeline.n_bvp == 0:
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(130)
