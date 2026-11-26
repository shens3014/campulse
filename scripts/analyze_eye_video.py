#!/usr/bin/env python3
"""Offline eye analysis for a local face video.

Exit codes: 0 success, 1 input error, 2 no usable signal (<20% valid frames).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_vendor = ROOT / ".vendor"
if _vendor.is_dir() and str(_vendor) not in sys.path:
    sys.path.insert(0, str(_vendor))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze eye metrics from a local face video.")
    p.add_argument("video", type=Path)
    p.add_argument("--subject", default="self")
    p.add_argument("--csv-out", type=Path, default=None)
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--experimental", action="store_true")
    p.add_argument("--no-gaze-model", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    video = args.video.expanduser().resolve()
    if not video.is_file():
        print(f"Video not found: {video}", file=sys.stderr)
        return 1

    import cv2

    from eye.calibration import GazeModel
    from eye.config import EyeConfig
    from eye.paths import gaze_model_path, landmarker_model_path
    from eye.summary import summary_to_dict, write_frames_csv, write_summary_json
    from eye.tracker import EyeTracker

    cfg = EyeConfig.load(args.config) if args.config else EyeConfig()
    cfg.experimental = bool(args.experimental)

    if not landmarker_model_path().is_file():
        print(f"Missing landmarker model: {landmarker_model_path()}", file=sys.stderr)
        return 1

    gaze_model = None
    gpath = gaze_model_path(args.subject)
    if not args.no_gaze_model and gpath.is_file():
        gaze_model = GazeModel.load(gpath)
        print(f"Loaded gaze model: {gpath}")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"Cannot open video: {video}", file=sys.stderr)
        return 1

    frames = []
    with EyeTracker(
        cfg,
        gaze_model=gaze_model,
        subject_id=args.subject,
        source=str(video),
    ) as tracker:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            # Prefer container timestamp when available
            msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = float(msec) / 1000.0 if msec and msec > 0 else len(frames) / 30.0
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(tracker.process(rgb, t))
        summary = tracker.summary()
    cap.release()

    if args.csv_out:
        write_frames_csv(args.csv_out, frames)
        print(f"Wrote CSV: {args.csv_out}")
    if args.json_out:
        write_summary_json(args.json_out, summary)
        print(f"Wrote JSON: {args.json_out}")

    print("--- Eye offline result ---")
    print(json.dumps(summary_to_dict(summary), indent=2))
    print("\nNote: research prototype only — keep video and inference on-device.")

    if summary.valid_ratio < 0.20:
        print("No usable eye signal (valid frames < 20%).", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
