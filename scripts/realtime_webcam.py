#!/usr/bin/env python3
"""Realtime FacePhys / open-rppg webcam monitor.

Runs entirely on-device. Press q to quit. Not a medical device.
"""

from __future__ import annotations

import argparse
import sys
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Realtime heart-rate preview from the local webcam."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index (default: 0)",
    )
    parser.add_argument(
        "--model",
        default="FacePhys.rlap",
        help="open-rppg model name (default: FacePhys.rlap)",
    )
    parser.add_argument(
        "--window-sec",
        type=float,
        default=10.0,
        help="Seconds of recent signal used for HR (default: 10)",
    )
    parser.add_argument(
        "--update-sec",
        type=float,
        default=1.0,
        help="How often to recompute HR in seconds (default: 1)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    import cv2
    import rppg

    print(f"Loading model: {args.model}")
    model = rppg.Model(args.model)

    current_hr = None
    current_sqi = None
    last_process_time = 0.0
    start = -abs(args.window_sec)

    print(
        "Opening camera. Grant macOS Camera permission to Terminal/Cursor if prompted."
    )
    print("Press q in the preview window to quit.")

    with model.video_capture(args.camera):
        for frame, box in model.preview:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            now = time.time()
            if now - last_process_time >= args.update_sec:
                result = model.hr(start=start)
                if result:
                    if result.get("hr") is not None:
                        current_hr = result["hr"]
                    current_sqi = result.get("SQI", result.get("sqi"))
                    hr_txt = f"{current_hr:.1f}" if current_hr is not None else "n/a"
                    sqi_txt = (
                        f"{current_sqi:.2f}" if current_sqi is not None else "n/a"
                    )
                    print(f"HR: {hr_txt} BPM | SQI: {sqi_txt}")
                last_process_time = now

            if box is not None:
                y1, y2 = box[0]
                x1, x2 = box[1]
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = (
                    f"HR: {current_hr:.1f}"
                    if current_hr is not None
                    else "HR: warming up"
                )
                cv2.putText(
                    frame_bgr,
                    label,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

            cv2.imshow("FacePhys realtime (local)", frame_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()
    print(
        "Stopped. Research prototype only — not for medical diagnosis. "
        "Video stayed on-device."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(130)
