#!/usr/bin/env python3
"""Realtime eye tracking from webcam.

Research prototype only — not a medical device. Press q to quit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_vendor = ROOT / ".vendor"
if _vendor.is_dir() and str(_vendor) not in sys.path:
    sys.path.insert(0, str(_vendor))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Realtime local eye tracking preview.")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--subject", default="self")
    p.add_argument("--record-csv", type=Path, default=None)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--experimental", action="store_true")
    p.add_argument("--save-video", action="store_true")
    p.add_argument("--no-gaze-model", action="store_true")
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


def main() -> int:
    args = parse_args()
    import cv2

    from eye.calibration import GazeModel
    from eye.config import EyeConfig
    from eye.overlay import draw_frame_overlay
    from eye.paths import gaze_model_path, landmarker_model_path, new_session_dir
    from eye.summary import write_frames_csv
    from eye.tracker import EyeTracker

    cfg = EyeConfig.load(args.config) if args.config else EyeConfig()
    cfg.experimental = bool(args.experimental)

    model_path = landmarker_model_path()
    if not model_path.is_file():
        print(f"Missing landmarker model: {model_path}", file=sys.stderr)
        print(
            "Download face_landmarker.task into models/eye/ "
            "(see docs/eye_tracking_design.md §4.2).",
            file=sys.stderr,
        )
        return 1

    gaze_model = None
    gpath = gaze_model_path(args.subject)
    if not args.no_gaze_model and gpath.is_file():
        gaze_model = GazeModel.load(gpath)
        print(f"Loaded gaze model: {gpath}")

    session_dir = None
    if args.record_csv is None:
        session_dir = new_session_dir(args.subject)
        csv_path = session_dir / "eye_frames.csv"
    else:
        csv_path = args.record_csv.expanduser().resolve()

    print("Opening camera. Press q to quit.")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Cannot open camera {args.camera}", file=sys.stderr)
        return 1

    # Latest-frame buffer (drop backlog)
    lock = threading.Lock()
    latest: dict = {"frame": None, "t": None, "stop": False}

    def reader() -> None:
        while not latest["stop"]:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with lock:
                latest["frame"] = frame
                latest["t"] = time.monotonic()

    th = threading.Thread(target=reader, daemon=True)
    th.start()

    writer = None
    frames = []
    t_start = time.monotonic()

    try:
        with EyeTracker(
            cfg,
            gaze_model=gaze_model,
            subject_id=args.subject,
            source=f"camera:{args.camera}",
        ) as tracker:
            while True:
                with lock:
                    frame = latest["frame"]
                    t = latest["t"]
                    latest["frame"] = None
                if frame is None or t is None:
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    time.sleep(0.001)
                    continue

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                state = tracker.process(rgb, t)
                frames.append(state)

                warmup = (t - t_start) < cfg.warmup_s
                vis = draw_frame_overlay(
                    frame,
                    state,
                    warmup=warmup,
                    experimental=cfg.experimental,
                    pose_drift=tracker.pose_drift_alert,
                )
                if args.save_video:
                    if writer is None and session_dir is not None:
                        h, w = vis.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(
                            str(session_dir / "preview.mp4"), fourcc, 30.0, (w, h)
                        )
                    if writer is not None:
                        writer.write(vis)

                cv2.imshow("Eye tracking (local)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            summary = tracker.summary()
    finally:
        latest["stop"] = True
        th.join(timeout=1.0)
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    write_frames_csv(csv_path, frames)
    print(f"Wrote CSV: {csv_path}")

    summary_path = (
        (session_dir / "summary.json") if session_dir else csv_path.with_suffix(".summary.json")
    )
    from eye.summary import write_summary_json as _ws

    try:
        _ws(summary_path, summary)
        print(f"Wrote summary: {summary_path}")
        print(json.dumps({
            "blinks": summary.blink["count"],
            "rate_per_min": summary.blink["rate_per_min"],
            "perclos": summary.blink["perclos_p80"],
            "valid_ratio": summary.valid_ratio,
            "duration_s": summary.duration_s,
        }, indent=2))
    except Exception as e:
        print(f"Summary write failed: {e}", file=sys.stderr)

    if session_dir is not None:
        meta = {
            "git": _git_rev(),
            "subject_id": args.subject,
            "source": f"camera:{args.camera}",
            "config": cfg.to_dict(),
            "save_video": bool(args.save_video),
            "gaze_model": str(gpath) if gaze_model else None,
        }
        try:
            import mediapipe as mp

            meta["mediapipe"] = mp.__version__
            if model_path.is_file():
                meta["landmarker_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()[:16]
        except Exception:
            pass
        (session_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print("Stopped. Research prototype only — video stayed on-device.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(130)
