#!/usr/bin/env python3
"""Emotion induction protocol + SAM labels (§8 / E3).

Clips are user-supplied via --clips JSON. Research prototype only.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GRAY = (128, 128, 128)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Affect induction protocol with SAM.")
    p.add_argument("--subject", default="self")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument(
        "--clips",
        type=Path,
        required=True,
        help='JSON map: {"amuse_video":"a.mp4","sad_video":"b.mp4","relax":"c.mp4","neutral_video":"d.mp4"}',
    )
    p.add_argument("--block-s", type=float, default=180.0)
    p.add_argument("--no-record", action="store_true")
    return p.parse_args()


def _canvas(sw, sh, text, sub=""):
    import cv2
    from apps.ui.text import draw_text

    img = np.full((sh, sw, 3), GRAY, dtype=np.uint8)
    draw_text(img, text, (40, sh // 2 - 20), font_size=40, color=(40, 40, 40))
    if sub:
        draw_text(img, sub, (40, sh - 60), font_size=22, color=(60, 60, 60))
    return img


def _sam_prompt(win, sw, sh, cv2, draw_text) -> dict | None:
    """Collect SAM valence then arousal (1-9). Esc skips."""
    result = {}
    for dim, prompt in (("valence", "效价 SAM 1–9（1不愉快…9愉快）"), ("arousal", "唤醒 SAM 1–9（1平静…9兴奋）")):
        buf = ""
        while True:
            img = _canvas(sw, sh, f"{prompt}: {buf or '?'}", "Enter 确认 / Esc 跳过")
            cv2.imshow(win, img)
            key = cv2.waitKey(0) & 0xFF
            if key == 27:
                return None
            if key in (13, 10):
                if buf.isdigit() and 1 <= int(buf) <= 9:
                    result[dim] = int(buf)
                    break
                buf = ""
                continue
            if key in (8, 127):
                buf = buf[:-1]
            elif ord("1") <= key <= ord("9"):
                buf = chr(key)
    return result


def _rest_cross(win, sw, sh, duration_s, cv2):
    t0 = time.monotonic()
    while time.monotonic() - t0 < duration_s:
        img = np.full((sh, sw, 3), GRAY, dtype=np.uint8)
        cx, cy = sw // 2, sh // 2
        cv2.line(img, (cx - 30, cy), (cx + 30, cy), (50, 50, 50), 2)
        cv2.line(img, (cx, cy - 30), (cx, cy + 30), (50, 50, 50), 2)
        rem = duration_s - (time.monotonic() - t0)
        cv2.putText(img, f"{rem:.0f}s", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 80, 80), 2)
        cv2.imshow(win, img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            raise KeyboardInterrupt
        if key == ord("s"):
            return "skip"
    return "ok"


def _play_clip(win, sw, sh, path: Path, duration_s: float, cv2) -> str:
    if not path.is_file():
        img = _canvas(sw, sh, f"缺少视频: {path.name}", "按 s 跳过")
        cv2.imshow(win, img)
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("s"), ord("q"), 27):
                return "skip"
    cap = cv2.VideoCapture(str(path))
    t0 = time.monotonic()
    while time.monotonic() - t0 < duration_s:
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        frame = cv2.resize(frame, (sw, sh))
        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            cap.release()
            raise KeyboardInterrupt
        if key == ord("s"):
            cap.release()
            return "skip"
    cap.release()
    return "ok"


def _stress_arith(win, sw, sh, duration_s, cv2, draw_text):
    """Timed subtract-13 task with reset on error."""
    t0 = time.monotonic()
    value = 1000
    buf = ""
    n_ok = n_bad = 0
    while time.monotonic() - t0 < duration_s:
        rem = duration_s - (time.monotonic() - t0)
        img = _canvas(sw, sh, f"{value} − 13 = {buf or '?'}", f"剩余 {rem:.0f}s  答对继续 / 答错重置")
        cv2.imshow(win, img)
        key = cv2.waitKey(50) & 0xFF
        if key == ord("q"):
            raise KeyboardInterrupt
        if key == ord("s"):
            return {"ok": n_ok, "bad": n_bad, "status": "skip"}
        if key in (8, 127):
            buf = buf[:-1]
        elif key in (13, 10):
            try:
                ans = int(buf)
            except ValueError:
                ans = None
            if ans == value - 13:
                value = ans
                n_ok += 1
            else:
                value = 1000
                n_bad += 1
            buf = ""
        elif ord("0") <= key <= ord("9") or key == ord("-"):
            buf += chr(key)
            if len(buf) > 5:
                buf = buf[-5:]
    return {"ok": n_ok, "bad": n_bad, "status": "ok"}


def main() -> int:
    args = parse_args()
    import cv2
    from apps.ui.text import draw_text
    from affect.config import AffectConfig
    from affect.neutral import NeutralModel
    from affect.paths import neutral_model_path
    from affect.tracker import AffectTracker
    from eye.config import EyeConfig
    from eye.paths import landmarker_model_path
    from eye.tracker import EyeTracker
    from fusion.capture import CaptureHub
    from fusion.config import FusionConfig
    from fusion.labels import LabelStore
    from fusion.paths import new_session_dir
    from fusion.timeline import Timeline

    clips = json.loads(args.clips.read_text())
    if not landmarker_model_path().is_file():
        print(f"Missing landmarker: {landmarker_model_path()}", file=sys.stderr)
        return 1

    session_dir = None if args.no_record else new_session_dir(args.subject, "affect")
    if session_dir:
        print(f"Session: {session_dir}")

    fusion_cfg = FusionConfig()
    eye_cfg = EyeConfig(output_blendshapes=True)
    aff_cfg = AffectConfig()
    neutral = NeutralModel.load(neutral_model_path(args.subject), aff_cfg) if neutral_model_path(args.subject).is_file() else NeutralModel(args.subject, aff_cfg)

    hub = CaptureHub(args.camera, fusion_cfg)
    timeline = Timeline(fusion_cfg)
    labels = LabelStore()
    if session_dir:
        labels.attach(session_dir / "labels.jsonl")
    results = []

    win = "Affect protocol"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow(win, np.full((720, 1280, 3), GRAY, dtype=np.uint8))
    cv2.waitKey(50)
    sw, sh = 1280, 720
    try:
        rect = cv2.getWindowImageRect(win)
        if rect[2] > 100:
            sw, sh = int(rect[2]), int(rect[3])
    except Exception:
        pass

    emotion_blocks = ["amuse_video", "sad_video", "stress"]
    random.shuffle(emotion_blocks)
    schedule = ["rest"]
    for b in emotion_blocks:
        schedule.append(b)
        schedule.append("washout")
    schedule.append("relax")

    hub.start()
    try:
        with EyeTracker(eye_cfg, subject_id=args.subject, source=f"camera:{args.camera}") as eye:
            affect = AffectTracker(aff_cfg, neutral=neutral, subject_id=args.subject)
            for block in schedule:
                t_abs = time.monotonic()
                te = timeline.rel(t_abs)
                labels.add_task(te, block, phase="start")
                status = "ok"
                detail = {}
                if block in ("rest", "washout"):
                    status = _rest_cross(win, sw, sh, min(args.block_s, 120.0) if block == "washout" else args.block_s, cv2)
                elif block == "stress":
                    detail = _stress_arith(win, sw, sh, args.block_s, cv2, draw_text)
                    status = detail.get("status", "ok")
                elif block in clips:
                    # Keep capturing while clip plays: pump a few frames around UI
                    status = _play_clip(win, sw, sh, Path(clips[block]), args.block_s, cv2)
                else:
                    status = "skip"
                # Pump camera during block for a bit of data if we had idle UI
                end = time.monotonic()
                # short capture burst after UI segments that didn't read camera
                burst_end = time.monotonic() + 2.0
                while time.monotonic() < burst_end:
                    item = hub.latest_for_eye()
                    if item is None:
                        time.sleep(0.01)
                        continue
                    rgb, ta = item
                    st = eye.process(rgb, ta)
                    timeline.add_eye(st, st.extras)
                    timeline.add_affect(affect.process(eye.last_landmarks, st, ta, rgb))

                te2 = timeline.rel(time.monotonic())
                labels.add_task(te2, block, phase="end")
                sam = None
                if block not in ("washout",) and status != "skip":
                    sam = _sam_prompt(win, sw, sh, cv2, draw_text)
                    if sam:
                        labels.add_sam(te2, sam["valence"], sam["arousal"])
                results.append({"block": block, "status": status, "sam": sam, "detail": detail})
                if status == "skip" and block == "rest":
                    break
    finally:
        hub.stop()
        cv2.destroyAllWindows()

    if session_dir:
        (session_dir / "protocol_results.json").write_text(
            json.dumps(
                {
                    "schedule": schedule,
                    "results": results,
                    "clips": {k: str(v) for k, v in clips.items()},
                    "disclaimer": "research prototype, not a medical device",
                },
                indent=2,
            )
        )
        print(f"Wrote {session_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(130)
