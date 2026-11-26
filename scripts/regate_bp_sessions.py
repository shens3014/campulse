#!/usr/bin/env python3
"""Offline: add eye gating + bp_features_v2 to existing BP sessions (§6.6).

For each session with face.mp4 / bvp.csv:
  1) run eye offline → eye_frames.csv
  2) build artifact mask → mask.csv
  3) extract features_v2.json (features.json left untouched)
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
    p = argparse.ArgumentParser(description="Re-gate BP sessions and write features_v2.")
    p.add_argument("--subject", default="self")
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--session", type=Path, default=None, help="Single session dir")
    p.add_argument("--config", type=Path, default=None, help="EyeConfig JSON")
    p.add_argument("--fusion-config", type=Path, default=None)
    p.add_argument("--experimental", action="store_true")
    p.add_argument("--skip-eye", action="store_true", help="Reuse existing eye_frames.csv")
    p.add_argument(
        "--max-artifact-ratio",
        type=float,
        default=0.3,
        help="Tag sessions above this ratio in meta (default 0.3)",
    )
    return p.parse_args()


def _run_eye(video: Path, csv_out: Path, args, cfg) -> int:
    import cv2

    from eye.calibration import GazeModel
    from eye.paths import gaze_model_path, landmarker_model_path
    from eye.summary import write_frames_csv
    from eye.tracker import EyeTracker

    if not landmarker_model_path().is_file():
        print(f"Missing landmarker: {landmarker_model_path()}", file=sys.stderr)
        return 1

    gaze_model = None
    gpath = gaze_model_path(args.subject)
    if gpath.is_file():
        gaze_model = GazeModel.load(gpath)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"Cannot open {video}", file=sys.stderr)
        return 1

    frames = []
    with EyeTracker(
        cfg, gaze_model=gaze_model, subject_id=args.subject, source=str(video)
    ) as tracker:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = float(msec) / 1000.0 if msec and msec > 0 else len(frames) / 30.0
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(tracker.process(rgb, t))
    cap.release()
    write_frames_csv(csv_out, frames)
    return 0


def process_session(session: Path, args, eye_cfg, fusion_cfg) -> int:
    from bp.features import FEATURES_SCHEMA_V2, extract_features_from_bvp, write_features_json
    from fusion.artifacts import artifact_intervals, write_mask_csv
    from fusion.io import load_bvp_csv, load_eye_frames_csv
    from fusion.motion import compute_motion

    video = session / "face.mp4"
    bvp_path = session / "bvp.csv"
    eye_csv = session / "eye_frames.csv"
    if not bvp_path.is_file():
        print(f"Skip {session.name}: no bvp.csv", file=sys.stderr)
        return 1

    if not args.skip_eye or not eye_csv.is_file():
        if not video.is_file():
            print(f"Skip {session.name}: no face.mp4 and no eye_frames.csv", file=sys.stderr)
            return 1
        print(f"[{session.name}] eye offline…")
        rc = _run_eye(video, eye_csv, args, eye_cfg)
        if rc != 0:
            return rc

    eye = load_eye_frames_csv(eye_csv)
    bvp = load_bvp_csv(bvp_path)
    motion = compute_motion(eye, fusion_cfg)
    report = artifact_intervals(eye, motion, config=fusion_cfg)
    write_mask_csv(session / "mask.csv", report)

    t0 = float(bvp.t[0]) if len(bvp) else 0.0
    t1 = float(bvp.t[-1]) if len(bvp) else 0.0
    artifact_ratio = report.artifact_ratio(t0, t1)

    summary = {}
    sp = session / "rppg_summary.json"
    if sp.is_file():
        summary = json.loads(sp.read_text())

    feats = extract_features_from_bvp(
        bvp.bvp_raw if len(bvp.bvp_raw) else bvp.bvp_filtered,
        bvp.t,
        hr=summary.get("hr"),
        sqi=summary.get("SQI", summary.get("sqi")),
        hrv=summary.get("hrv") or {},
        mask=report.mask,
        version="v2",
    )
    feats["artifact_ratio"] = float(artifact_ratio)
    write_features_json(session, feats, name="features_v2.json")

    meta_path = session / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    meta["bp_features_v2"] = {
        "schema": FEATURES_SCHEMA_V2,
        "artifact_ratio": artifact_ratio,
        "exclude_default": bool(artifact_ratio > args.max_artifact_ratio),
        "max_artifact_ratio": args.max_artifact_ratio,
        "n_mask_intervals": len(report.labeled),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(
        f"[{session.name}] artifact_ratio={artifact_ratio:.3f} "
        f"intervals={len(report.labeled)} → features_v2.json"
    )
    return 0


def main() -> int:
    args = parse_args()
    from eye.config import EyeConfig
    from fusion.config import FusionConfig
    from bp.paths import DATA_ROOT, iter_sessions

    eye_cfg = EyeConfig.load(args.config) if args.config else EyeConfig()
    eye_cfg.experimental = bool(args.experimental)
    fusion_cfg = (
        FusionConfig.load(args.fusion_config) if args.fusion_config else FusionConfig()
    )
    data_root = args.data_root.expanduser().resolve() if args.data_root else DATA_ROOT

    if args.session:
        sessions = [args.session.expanduser().resolve()]
    else:
        sessions = list(iter_sessions(args.subject, data_root))

    if not sessions:
        print("No sessions found.", file=sys.stderr)
        return 1

    n_ok = 0
    for session in sessions:
        try:
            if process_session(session, args, eye_cfg, fusion_cfg) == 0:
                n_ok += 1
        except Exception as exc:
            print(f"Skip {session}: {exc}", file=sys.stderr)

    print(f"Done: {n_ok}/{len(sessions)} sessions. Research prototype only.")
    return 0 if n_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
