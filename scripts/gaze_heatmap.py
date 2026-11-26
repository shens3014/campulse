#!/usr/bin/env python3
"""A5: stimulus-image gaze heatmap + AOI analysis.

Research prototype only — not a medical device.
"""

from __future__ import annotations

import argparse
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gaze heatmap / AOI on a stimulus image.")
    p.add_argument("--subject", default="self")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--aoi", type=Path, default=None, help="AOI JSON (image px)")
    p.add_argument("--grid", choices=["auto", "none"], default="none")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--fusion-config", type=Path, default=None)
    p.add_argument("--no-record", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import cv2

    from apps.aoi.fixations import GazeSample, idt_fixations
    from apps.aoi.grid import (
        auto_grid,
        error_radius_px,
        load_aoi_json,
        warn_small_aois,
    )
    from apps.aoi.heatmap import render_heatmap, render_scanpath
    from apps.aoi.metrics import aoi_metrics
    from apps.ui.fullscreen import (
        apply_recenter_offset,
        letterbox,
        open_fullscreen,
        run_recenter,
        screen_norm_to_image_px,
        screen_size,
    )
    from apps.ui.text import draw_text
    from eye.calibration import GazeModel
    from eye.config import EyeConfig
    from eye.paths import gaze_model_path, landmarker_model_path
    from eye.tracker import EyeTracker
    from fusion.capture import CaptureHub
    from fusion.config import FusionConfig
    from fusion.paths import new_session_dir

    if not args.image.is_file():
        print(f"Image not found: {args.image}", file=sys.stderr)
        return 1
    gpath = gaze_model_path(args.subject)
    if not gpath.is_file():
        print(f"Missing gaze model: {gpath} — run calibrate_gaze.py first", file=sys.stderr)
        return 3
    if not landmarker_model_path().is_file():
        print(f"Missing landmarker: {landmarker_model_path()}", file=sys.stderr)
        return 1

    eye_cfg = EyeConfig.load(args.config) if args.config else EyeConfig()
    fusion_cfg = (
        FusionConfig.load(args.fusion_config) if args.fusion_config else FusionConfig()
    )
    acfg = fusion_cfg.aoi

    gaze_model = GazeModel.load(gpath)
    val_err = gaze_model.val_err_deg
    if val_err is None or not np.isfinite(val_err):
        print("Gaze model has no validation error — recalibrate.", file=sys.stderr)
        return 3
    if val_err > acfg.calib_max_err_deg:
        print(
            f"Validation error {val_err:.2f}° > {acfg.calib_max_err_deg}° — refuse A5.",
            file=sys.stderr,
        )
        return 3
    print(f"Loaded gaze model (val_err={val_err:.2f}°)")

    stim = cv2.imread(str(args.image))
    if stim is None:
        print(f"Failed to read image: {args.image}", file=sys.stderr)
        return 1
    ih, iw = stim.shape[:2]

    theta = float(val_err)
    r_px = error_radius_px(
        theta, gaze_model.distance_cm, (iw, ih), ppi=acfg.ppi
    )
    # Also compute r on full screen for drift warning in deg→px of image scale
    print(f"Error radius r ≈ {r_px:.1f} px (image), min AOI side ≥ {2 * r_px:.1f} px")

    aois = []
    if args.aoi:
        aois = load_aoi_json(args.aoi)
        small = warn_small_aois(aois, r_px, min_side_mult=acfg.min_aoi_mult)
        if small:
            print(f"WARNING: AOIs smaller than 2r: {small}")
    elif args.grid == "auto":
        aois = auto_grid((iw, ih), r_px, min_side_mult=acfg.min_aoi_mult)
        print(f"Auto grid: {len(aois)} AOIs")

    session_dir = None if args.no_record else new_session_dir(args.subject, "heatmap")
    if session_dir:
        print(f"Session dir: {session_dir}")

    hub = CaptureHub(args.camera, fusion_cfg)
    sw, sh = screen_size(cv2)
    win = open_fullscreen(cv2, "heatmap")
    canvas0, meta = letterbox(stim, sw, sh)
    # Prefer actual window size
    try:
        rect = cv2.getWindowImageRect(win)
        if rect[2] > 100 and rect[3] > 100:
            sw, sh = int(rect[2]), int(rect[3])
            canvas0, meta = letterbox(stim, sw, sh)
    except Exception:
        pass

    latest_xy: list[tuple[float, float] | None] = [None]
    samples: list[GazeSample] = []
    t_stim0 = 0.0
    drift_start: tuple[float, float] | None = None
    drift_end: tuple[float, float] | None = None

    def sample_fn():
        return latest_xy[0]

    try:
        hub.start()
        with EyeTracker(
            eye_cfg,
            gaze_model=gaze_model,
            subject_id=args.subject,
            source=f"camera:{args.camera}",
        ) as tracker:

            def pump():
                item = hub.latest_for_eye()
                if item is None:
                    return None
                rgb, t_abs = item
                state = tracker.process(rgb, t_abs)
                xy = state.gaze.screen_xy
                latest_xy[0] = xy
                return state

            # Start recenter
            print("一点漂移校正…")
            while hub.latest_for_eye() is None:
                time.sleep(0.01)
            pred = run_recenter(
                cv2=cv2,
                win=win,
                sw=sw,
                sh=sh,
                duration_s=acfg.recenter_s,
                sample_fn=lambda: (pump() and latest_xy[0]) or latest_xy[0],
            )
            if pred is not None:
                dx, dy = apply_recenter_offset(gaze_model, pred)
                drift_start = (dx, dy)
                print(f"Recenter offset: dx={dx:.4f} dy={dy:.4f}")
            else:
                print("Recenter skipped (too few samples)")

            # Stimulus
            print(f"Showing stimulus for {args.duration:.0f}s — press q to end early")
            t_stim0 = time.monotonic()
            while time.monotonic() - t_stim0 < args.duration:
                state = pump()
                canvas = canvas0.copy()
                rem = args.duration - (time.monotonic() - t_stim0)
                draw_text(canvas, f"{rem:.0f}s", (20, 30), font_size=22)
                if state is not None and state.gaze.screen_xy is not None:
                    nx, ny = state.gaze.screen_xy
                    img_xy = screen_norm_to_image_px(nx, ny, meta)
                    eyes_closed = False
                    if state.blink.openness is not None and state.blink.openness < 0.2:
                        eyes_closed = True
                    if img_xy is not None:
                        samples.append(
                            GazeSample(
                                t=time.monotonic() - t_stim0,
                                x=img_xy[0],
                                y=img_xy[1],
                                eyes_closed=eyes_closed,
                            )
                        )
                        # preview cursor
                        sx, sy = int(nx * sw), int(ny * sh)
                        cv2.circle(canvas, (sx, sy), 10, (0, 220, 255), 2)
                cv2.imshow(win, canvas)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                    break

            # End recenter for drift estimate
            gaze_model.clear_recenter()
            pred2 = run_recenter(
                cv2=cv2,
                win=win,
                sw=sw,
                sh=sh,
                duration_s=acfg.recenter_s,
                sample_fn=lambda: (pump() and latest_xy[0]) or latest_xy[0],
                label="结束校正",
            )
            if pred2 is not None:
                drift_end = (pred2[0] - 0.5, pred2[1] - 0.5)
    finally:
        hub.stop()
        cv2.destroyAllWindows()

    dispersion = acfg.idt_dispersion_mult * r_px
    fixations = idt_fixations(
        samples, dispersion_px=dispersion, min_duration_s=acfg.idt_min_duration_s
    )
    print(f"Samples={len(samples)}  fixations={len(fixations)}")

    report = None
    if aois:
        report = aoi_metrics(fixations, aois, t0=0.0)
        top = max(report.stats, key=lambda s: s.dwell_s) if report.stats else None
        if top:
            print(f"Top AOI: {top.aoi_id} dwell={top.dwell_s:.2f}s")
        if report.unvisited:
            print(f"Unvisited: {report.unvisited}")

    # Drift warning in image-px equivalent
    drift_warning = False
    drift_px = None
    if drift_start is not None and drift_end is not None:
        # offset difference in normalized screen → image px via meta scale
        dnx = drift_end[0] - drift_start[0]
        dny = drift_end[1] - drift_start[1]
        drift_px = float(np.hypot(dnx * meta["sw"], dny * meta["sh"]))
        if drift_px > acfg.drift_warn_mult * r_px:
            drift_warning = True
            print(f"DRIFT WARNING: session drift ≈ {drift_px:.1f} px > {acfg.drift_warn_mult}*r")

    heatmap = render_heatmap(stim, fixations, sigma_px=r_px, alpha=acfg.heatmap_alpha)
    scanpath = render_scanpath(stim, fixations, aois=aois or None)
    if drift_warning:
        draw_text(heatmap, "结果可能偏移", (20, 40), font_size=28, color=(0, 0, 255))
        draw_text(scanpath, "结果可能偏移", (20, 40), font_size=28, color=(0, 0, 255))

    if session_dir:
        cv2.imwrite(str(session_dir / "heatmap.png"), heatmap)
        cv2.imwrite(str(session_dir / "scanpath.png"), scanpath)
        payload = {
            "schema": "aoi_stats_v0",
            "subject": args.subject,
            "image": str(args.image),
            "duration_s": args.duration,
            "val_err_deg": val_err,
            "r_px": r_px,
            "n_samples": len(samples),
            "n_fixations": len(fixations),
            "drift_start": list(drift_start) if drift_start else None,
            "drift_end": list(drift_end) if drift_end else None,
            "drift_px": drift_px,
            "drift_warning": drift_warning,
            "aoi": report.to_dict() if report else None,
            "fixations": [
                {
                    "t_start": f.t_start,
                    "t_end": f.t_end,
                    "x": f.x,
                    "y": f.y,
                    "duration_s": f.duration_s,
                }
                for f in fixations
            ],
            "fusion_config": fusion_cfg.to_dict(),
        }
        (session_dir / "aoi_stats.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False)
        )
        print(f"Wrote {session_dir / 'heatmap.png'}")
        print(f"Wrote {session_dir / 'aoi_stats.json'}")
    else:
        # show briefly
        cv2.imshow("heatmap_result", heatmap)
        cv2.waitKey(1500)
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
