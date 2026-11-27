#!/usr/bin/env python3
"""Paced breathing with a local pulse-interval lock score.

Research prototype, not a medical device. Practice can change breathing on
purpose, so this script does not show stress or fatigue numbers.
The breathing-rate estimate has not been checked against a belt or metronome
until docs/respiration_hrv_design.md R3 is filled in.
"""

from __future__ import annotations

import json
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


def parse_args():
    import argparse

    p = argparse.ArgumentParser(description="Local paced-breathing practice.")
    p.add_argument("--subject", default="self")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--minutes", type=float, default=5.0)
    p.add_argument("--inhale-s", type=float, default=4.0)
    p.add_argument("--exhale-s", type=float, default=6.0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    from fusion.breathing_coach import pace_lock, pace_phase, validate_pace

    try:
        bpm = validate_pace(args.inhale_s, args.exhale_s)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    import cv2

    from apps.ui.text import text_overlay
    from eye.config import EyeConfig
    from eye.paths import landmarker_model_path
    from eye.tracker import EyeTracker
    from fusion.artifacts import artifact_intervals
    from fusion.capture import CaptureHub
    from fusion.config import BreathingCoachConfig, FusionConfig
    from fusion.gated_hr import gated_hrv
    from fusion.paths import new_session_dir
    from fusion.rppg_stream import RppgStream
    from fusion.timeline import Timeline
    from fusion.windows import _rule_ratio

    if not landmarker_model_path().is_file():
        print(f"缺少面部模型：{landmarker_model_path()}", file=sys.stderr)
        return 1

    cfg = FusionConfig()
    coach = BreathingCoachConfig(inhale_s=args.inhale_s, exhale_s=args.exhale_s)
    target_hz = 1.0 / (args.inhale_s + args.exhale_s)
    print("练习模式。压力和疲劳数字已关闭。感到头晕就停止。这不是治疗。")
    print("呼吸率尚未与节拍器或胸带对照。")
    print(f"节拍 {bpm:.1f} 次/分，吸 {args.inhale_s:.0f} 秒，呼 {args.exhale_s:.0f} 秒。q 退出。")

    hub = CaptureHub(args.camera, cfg)
    stream = RppgStream(config=cfg)
    stream.attach_queue(hub.subscribe_all_frames())
    timeline = Timeline(cfg)
    locks: list[float] = []
    rejects = 0
    last_lock = None
    last_reasons: list[str] = []
    next_calc = 0.0
    session_dir = None
    t_start = time.monotonic()

    try:
        hub.start()
        for _ in range(200):
            item = hub.latest_for_eye()
            if item is not None:
                timeline.set_t0(item[1])
                stream.session_t0 = item[1]
                break
            time.sleep(0.01)
        else:
            print("没有摄像头画面。", file=sys.stderr)
            return 1
        session_dir = new_session_dir(args.subject, "breath")
        stream.start(session_t0=timeline.t0)
        t_start = time.monotonic()
        deadline = t_start + args.minutes * 60.0
        with EyeTracker(EyeConfig(), subject_id=args.subject, source=f"camera:{args.camera}") as tracker:
            while time.monotonic() < deadline:
                item = hub.latest_for_eye()
                if item is None:
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue
                rgb, t_abs = item
                state = tracker.process(rgb, t_abs)
                timeline.add_eye(state, state.extras)
                chunk = stream.pull_bvp()
                if chunk is not None:
                    timeline.add_bvp(chunk)
                te = timeline.rel(t_abs)
                if te >= coach.warmup_s and te >= next_calc and timeline.n_bvp >= 60:
                    next_calc = te + 5.0
                    bvp = timeline.bvp_slice(max(0.0, te - coach.lock_window_s), te + 1e-3)
                    eye = timeline.eye_slice(max(0.0, te - coach.lock_window_s - 5), te + 1e-3)
                    report = artifact_intervals(eye, config=cfg)
                    hrv = gated_hrv(
                        bvp,
                        report.mask,
                        cfg,
                        t_end=te,
                        window_s=coach.lock_window_s,
                    )
                    speech = _rule_ratio(report.by_rule, ["speech"], te - coach.lock_window_s, te)
                    motion = _rule_ratio(
                        report.by_rule,
                        ["head_rotation", "face_translation", "eye_movement"],
                        te - coach.lock_window_s,
                        te,
                    )
                    result = pace_lock(
                        hrv.clean_ibi_s,
                        target_hz,
                        coverage=hrv.coverage,
                        speech_ratio=speech,
                        motion_ratio=motion,
                        config=coach,
                    )
                    last_lock = result.lock
                    last_reasons = result.reasons
                    if result.lock is None:
                        rejects += 1
                    else:
                        locks.append(result.lock)

                phase, progress = pace_phase(time.monotonic() - t_start, args.inhale_s, args.exhale_s)
                canvas = np.full((720, 960, 3), (32, 36, 42), dtype=np.uint8)
                title = "吸气" if phase == "inhale" else "呼气"
                bar_w = int(640 * progress)
                color = (90, 170, 120) if phase == "inhale" else (80, 140, 180)
                cv2.rectangle(canvas, (80, 280), (80 + bar_w, 340), color, -1)
                cv2.rectangle(canvas, (80, 280), (720, 340), (80, 80, 80), 2)
                if te < coach.warmup_s:
                    score = "吻合：积累中"
                elif last_lock is None:
                    score = "吻合：不算（" + ("、".join(last_reasons) or "等待") + "）"
                else:
                    score = f"吻合：{last_lock:.2f}"
                with text_overlay(canvas) as put:
                    put(title, (80, 80), font_size=72, color=(230, 230, 230))
                    put("感到头晕就停止。这不是治疗。", (80, 180), font_size=28, color=(180, 180, 180))
                    put(score, (80, 400), font_size=36, color=(230, 230, 230))
                    put(
                        "呼吸率尚未与节拍器或胸带对照",
                        (80, 460),
                        font_size=24,
                        color=(160, 160, 160),
                    )
                    put("q 退出", (80, 640), font_size=24, color=(160, 160, 160))
                cv2.imshow("breathing coach", canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        stream.stop()
        hub.stop()
        cv2.destroyAllWindows()

    if session_dir is None:
        return 1
    elapsed = max(0.0, time.monotonic() - t_start)
    summary = {
        "subject_id": args.subject,
        "inhale_s": args.inhale_s,
        "exhale_s": args.exhale_s,
        "breaths_per_min": bpm,
        "duration_s": elapsed,
        "lock_median": None if not locks else float(np.median(locks)),
        "lock_high_ratio": None
        if not locks
        else float(sum(v >= coach.lock_high for v in locks) / len(locks)),
        "reject_count": rejects,
        "disclaimer": (
            "Research prototype. Not a medical device. "
            "Lock score is not a treatment outcome. "
            "Breathing rate has not been validated against a belt."
        ),
    }
    (session_dir / "coach_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"写入 {session_dir / 'coach_summary.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n中断。")
        raise SystemExit(130)
