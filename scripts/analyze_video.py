#!/usr/bin/env python3
"""Offline FacePhys / open-rppg video analysis.

Runs entirely on-device. Not a medical device.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate heart rate from a local face video with FacePhys."
    )
    parser.add_argument("video", type=Path, help="Path to a local video file")
    parser.add_argument(
        "--model",
        default="FacePhys.rlap",
        help="open-rppg model name (default: FacePhys.rlap)",
    )
    parser.add_argument(
        "--bvp-csv",
        type=Path,
        default=None,
        help="Optional path to save BVP waveform as CSV",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save summary metrics as JSON",
    )
    return parser.parse_args()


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


def main() -> int:
    args = parse_args()
    video_path = args.video.expanduser().resolve()
    if not video_path.is_file():
        print(f"Video not found: {video_path}", file=sys.stderr)
        return 1

    import rppg

    print(f"Loading model: {args.model}")
    model = rppg.Model(args.model)

    print(f"Processing: {video_path}")
    results = model.process_video(str(video_path))
    if not results:
        print(
            "No usable rPPG signal. Check that a clear face is visible "
            "and the clip is long enough (>= ~2s of detected face).",
            file=sys.stderr,
        )
        return 2

    hr = results.get("hr")
    sqi = results.get("SQI", results.get("sqi"))
    latency = results.get("latency")
    hrv = results.get("hrv") or {}
    bvp, ts = model.bvp()

    print("--- FacePhys offline result ---")
    print(f"HR (FFT):     {hr}")
    print(f"SQI:          {sqi}")
    if latency is not None:
        print(f"Latency:      {latency}")
    if hrv:
        print("HRV:")
        for key in (
            "bpm",
            "ibi",
            "sdnn",
            "rmssd",
            "pnn50",
            "LF/HF",
            "breathingrate",
        ):
            if key in hrv:
                print(f"  {key}: {hrv[key]}")

    if args.bvp_csv is not None:
        out = args.bvp_csv.expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["index", "timestamp", "bvp"])
            if bvp is None or len(bvp) == 0:
                print(
                    "Warning: no BVP waveform available; wrote header only.",
                    file=sys.stderr,
                )
            else:
                for i, value in enumerate(bvp):
                    t = ts[i] if ts is not None and i < len(ts) else ""
                    writer.writerow([i, t, float(value)])
        print(f"Wrote BVP CSV: {out}")

    if args.json_out is not None:
        summary = {
            "video": str(video_path),
            "model": args.model,
            "hr": hr,
            "SQI": sqi,
            "latency": latency,
            "hrv": hrv,
            "bvp_samples": int(len(bvp)) if bvp is not None else 0,
        }
        out = args.json_out.expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(_to_serializable(summary), indent=2))
        print(f"Wrote JSON: {out}")

    print(
        "\nNote: research prototype only — not for medical diagnosis. "
        "Keep video and inference on-device."
    )

    if hr is None or (bvp is None or len(bvp) == 0):
        print(
            "Warning: no usable heart-rate signal (face missing or clip too short).",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
