#!/usr/bin/env python3
"""Collect one BP calibration session: face video + cuff labels + FacePhys BVP.

Research prototype only — not a medical device.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bp.features import extract_features_from_bvp, write_features_json
from bp.paths import new_session_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Record a face video and pair it with cuff BP readings."
    )
    p.add_argument(
        "--subject",
        default="self",
        help="Subject id used for personal models (default: self)",
    )
    p.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    p.add_argument(
        "--duration",
        type=float,
        default=45.0,
        help="Recording length in seconds (default: 45)",
    )
    p.add_argument(
        "--model",
        default="FacePhys.rlap",
        help="open-rppg model name (default: FacePhys.rlap)",
    )
    p.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override data/bp root",
    )
    p.add_argument(
        "--sbp",
        type=float,
        nargs="*",
        default=None,
        help="Optional systolic readings (mmHg). If omitted, prompt interactively.",
    )
    p.add_argument(
        "--dbp",
        type=float,
        nargs="*",
        default=None,
        help="Optional diastolic readings (mmHg). Must match --sbp count.",
    )
    p.add_argument(
        "--skip-rppg",
        action="store_true",
        help="Only record video + labels; skip FacePhys processing",
    )
    p.add_argument(
        "--skip-setup",
        action="store_true",
        help="Skip the 8s picture check (recorded as setup_skipped)",
    )
    return p.parse_args()


def _prompt_cuff_readings() -> tuple[list[float], list[float]]:
    print(
        "\nMeasure BP with an upper-arm cuff now (sit still, arm at heart level)."
    )
    print("Enter 1–3 readings. Format per line: SBP DBP   (example: 118 76)")
    print("Empty line to finish.\n")
    sbps: list[float] = []
    dbps: list[float] = []
    while len(sbps) < 3:
        line = input(f"Reading {len(sbps) + 1} (SBP DBP): ").strip()
        if not line:
            break
        parts = line.replace(",", " ").split()
        if len(parts) != 2:
            print("  Need two numbers: SBP DBP")
            continue
        try:
            sbp = float(parts[0])
            dbp = float(parts[1])
        except ValueError:
            print("  Invalid numbers")
            continue
        if not (70 <= sbp <= 250 and 40 <= dbp <= 150 and dbp < sbp):
            print("  Values look out of range; re-enter or fix cuff.")
            continue
        sbps.append(sbp)
        dbps.append(dbp)
    if not sbps:
        raise SystemExit("No cuff readings entered; aborting.")
    return sbps, dbps


def _to_serializable(value):
    if isinstance(value, dict):
        return {k: _to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except ImportError:
        pass
    return value


def record_face_video(
    camera: int, duration: float, out_path: Path
) -> dict:
    import cv2

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera {camera}. Check macOS Camera permission."
        )

    # Warm up a few frames for AE
    for _ in range(10):
        cap.read()

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    fps_cam = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    # macOS AVFoundation often misreports CAP_PROP_FPS (e.g. 15 while delivering 30),
    # so the container rate must come from measured frame arrivals.
    probe_t = []
    for _ in range(31):
        if cap.read()[0]:
            probe_t.append(time.time())
    fps_measured = (len(probe_t) - 1) / (probe_t[-1] - probe_t[0]) if len(probe_t) > 1 else 0.0
    fps_write = fps_measured if 1 <= fps_measured <= 120 else 30.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps_write, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open VideoWriter for {out_path}")

    print(
        f"Recording {duration:.0f}s → {out_path.name}. Keep face centered, stay still."
    )
    print("Preview window: press q to abort.")
    start = time.time()
    frames = 0
    frame_ts: list[float] = []
    aborted = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            elapsed = time.time() - start
            if elapsed >= duration:
                break
            writer.write(frame)
            frame_ts.append(elapsed)
            frames += 1
            remain = max(0.0, duration - elapsed)
            cv2.putText(
                frame,
                f"REC {remain:4.1f}s",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
            )
            cv2.imshow("BP collect (local)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                aborted = True
                break
    finally:
        writer.release()
        cap.release()
        cv2.destroyAllWindows()

    if aborted or frames < 30:
        if out_path.exists():
            out_path.unlink()
        raise RuntimeError("Recording aborted or too short.")

    actual_fps = frames / max(time.time() - start, 1e-6)
    ts_path = out_path.with_name("frame_ts.csv")
    with ts_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "t"])
        for i, t in enumerate(frame_ts):
            w.writerow([i, f"{t:.6f}"])
    return {
        "frames": frames,
        "width": width,
        "height": height,
        "fps_requested": fps_cam,
        "fps_written": fps_write,
        "fps_actual": actual_fps,
        "duration_sec": time.time() - start,
        "frame_ts": ts_path.name,
    }


def _load_frame_ts(session_dir: Path) -> list[float] | None:
    path = session_dir / "frame_ts.csv"
    if not path.is_file():
        return None
    with path.open() as f:
        return [float(row["t"]) for row in csv.DictReader(f)]


def _run_with_frame_ts(model, video_path: Path, frame_ts: list[float]) -> dict | None:
    """Feed decoded frames with their capture timestamps instead of container time."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    with model:
        for t in frame_ts:
            ok, frame = cap.read()
            if not ok:
                break
            model.update_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), t)
    cap.release()
    return model.hr()


def process_with_facephys(video_path: Path, model_name: str, session_dir: Path) -> dict:
    import rppg

    print(f"Running FacePhys ({model_name}) on recorded video…")
    model = rppg.Model(model_name)
    frame_ts = _load_frame_ts(session_dir)
    if frame_ts:
        results = _run_with_frame_ts(model, video_path, frame_ts)
    else:
        results = model.process_video(str(video_path))
    if not results:
        raise RuntimeError("FacePhys returned no usable signal (face / length?).")

    hr = results.get("hr")
    sqi = results.get("SQI", results.get("sqi"))
    hrv = results.get("hrv") or {}
    bvp, ts = model.bvp()

    bvp_path = session_dir / "bvp.csv"
    with bvp_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "timestamp", "bvp"])
        if bvp is not None:
            for i, value in enumerate(bvp):
                t = ts[i] if ts is not None and i < len(ts) else ""
                writer.writerow([i, t, float(value)])

    summary = {
        "video": str(video_path),
        "model": model_name,
        "hr": hr,
        "SQI": sqi,
        "latency": results.get("latency"),
        "hrv": hrv,
        "bvp_samples": int(len(bvp)) if bvp is not None else 0,
    }
    (session_dir / "rppg_summary.json").write_text(
        json.dumps(_to_serializable(summary), indent=2)
    )

    feats = extract_features_from_bvp(bvp, ts, hr=hr, sqi=sqi, hrv=hrv)
    write_features_json(session_dir, feats)
    return summary | {"features": feats}


def main() -> int:
    args = parse_args()

    if (args.sbp is None) ^ (args.dbp is None):
        print("Provide both --sbp and --dbp, or neither.", file=sys.stderr)
        return 2
    if args.sbp is not None and args.dbp is not None and len(args.sbp) != len(args.dbp):
        print("--sbp and --dbp must have the same count.", file=sys.stderr)
        return 2

    data_root = args.data_root.expanduser().resolve() if args.data_root else None
    setup_skipped = bool(args.skip_setup)
    if not args.skip_setup:
        from fusion.setup_gate import run_setup_gate

        gate = run_setup_gate(args.camera, args.subject)
        if gate == "abort":
            print("开测检查已退出，没有建立会话目录。")
            return 0
        if gate in ("unavailable", "camera"):
            return 1
        setup_skipped = gate == "skipped"
    session_dir = new_session_dir(args.subject, data_root)
    video_path = session_dir / "face.mp4"
    print(f"Session dir: {session_dir}")

    try:
        rec_meta = record_face_video(args.camera, args.duration, video_path)
    except Exception as exc:
        print(f"Record failed: {exc}", file=sys.stderr)
        # Clean empty session if possible
        try:
            if session_dir.exists() and not any(session_dir.iterdir()):
                session_dir.rmdir()
        except OSError:
            pass
        return 1

    if args.sbp is not None:
        sbps, dbps = list(args.sbp), list(args.dbp)
    else:
        sbps, dbps = _prompt_cuff_readings()

    sbp_mean = sum(sbps) / len(sbps)
    dbp_mean = sum(dbps) / len(dbps)

    meta = {
        "subject_id": args.subject,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "video": "face.mp4",
        "cuff": {
            "sbp_readings": sbps,
            "dbp_readings": dbps,
            "sbp": sbp_mean,
            "dbp": dbp_mean,
            "unit": "mmHg",
            "device": "upper_arm_cuff",
        },
        "recording": rec_meta,
        "notes": "",
        "setup_skipped": setup_skipped,
        "disclaimer": (
            "Research prototype only. Not for diagnosis or clinical decisions."
        ),
    }

    rppg_info = None
    if not args.skip_rppg:
        try:
            rppg_info = process_with_facephys(video_path, args.model, session_dir)
            meta["rppg"] = _to_serializable(
                {
                    "hr": rppg_info.get("hr"),
                    "SQI": rppg_info.get("SQI"),
                    "model": args.model,
                }
            )
        except Exception as exc:
            print(f"FacePhys processing failed: {exc}", file=sys.stderr)
            meta["rppg_error"] = str(exc)

    (session_dir / "meta.json").write_text(
        json.dumps(_to_serializable(meta), indent=2)
    )

    print("\n--- Session saved ---")
    print(f"Path:  {session_dir}")
    print(f"Cuff:  {sbp_mean:.0f}/{dbp_mean:.0f} mmHg  (n={len(sbps)})")
    if rppg_info:
        hr = rppg_info.get("hr")
        sqi = rppg_info.get("SQI")
        hr_txt = f"{float(hr):.1f}" if hr is not None else "n/a"
        sqi_txt = f"{float(sqi):.3f}" if sqi is not None else "n/a"
        print(f"rPPG:  HR={hr_txt}  SQI={sqi_txt}")
    print(
        "\nNext: collect ~20–30 sessions, then:\n"
        f"  python scripts/train_bp_model.py --subject {args.subject}"
    )
    print("Research prototype only — not a medical device.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(130)
