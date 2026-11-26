#!/usr/bin/env python3
"""A6: reading behaviour session (layout + return sweeps + paragraph HMM).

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
    p = argparse.ArgumentParser(description="Reading behaviour analysis session.")
    p.add_argument("--subject", default="self")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--text", type=Path, required=True)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--fusion-config", type=Path, default=None)
    p.add_argument("--probes", action="store_true", help="Periodic mind-wander probes")
    p.add_argument("--duration", type=float, default=None, help="Max seconds (default: full text)")
    p.add_argument("--no-record", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import cv2

    from apps.aoi.grid import error_radius_px
    from apps.reading.layout import layout_text
    from apps.reading.metrics import reading_metrics
    from apps.reading.sweeps import IrisSample, SweepDetector
    from apps.reading.tracker import ParagraphTracker, viterbi_path
    from apps.ui.fullscreen import (
        apply_recenter_offset,
        open_fullscreen,
        run_recenter,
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

    if not args.text.is_file():
        print(f"Text not found: {args.text}", file=sys.stderr)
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
    rcfg = fusion_cfg.reading
    acfg = fusion_cfg.aoi

    gaze_model = GazeModel.load(gpath)
    val_err = gaze_model.val_err_deg
    if val_err is None or not np.isfinite(val_err) or val_err > rcfg.calib_max_err_deg:
        print(
            f"Calibration not ready (val_err={val_err}) — need ≤ {rcfg.calib_max_err_deg}°",
            file=sys.stderr,
        )
        return 3

    text = args.text.read_text(encoding="utf-8")
    sw, sh = screen_size(cv2)
    # provisional r using gaze screen size
    r_px = error_radius_px(
        float(val_err),
        gaze_model.distance_cm,
        gaze_model.screen_px,
        ppi=acfg.ppi,
    )
    layout = layout_text(text, (sw, sh), config=rcfg, r_px=r_px)
    if layout.short_paragraphs:
        print(
            f"WARNING: short paragraphs (page-level only): {layout.short_paragraphs}"
        )
    print(f"Layout: {len(layout.paragraphs)} paragraphs, font={layout.font_size}px")

    session_dir = None if args.no_record else new_session_dir(args.subject, "reading")
    if session_dir:
        print(f"Session dir: {session_dir}")

    hub = CaptureHub(args.camera, fusion_cfg)
    win = open_fullscreen(cv2, "reading")
    try:
        rect = cv2.getWindowImageRect(win)
        if rect[2] > 100 and rect[3] > 100:
            sw, sh = int(rect[2]), int(rect[3])
            layout = layout_text(text, (sw, sh), config=rcfg, r_px=r_px)
    except Exception:
        pass

    paras = layout.paragraphs
    text_x0 = min((p.x0 for p in paras), default=0.0)
    text_x1 = max((p.x1 for p in paras), default=float(sw))
    tracker_hmm = ParagraphTracker(
        paragraphs=paras,
        text_x0=text_x0,
        text_x1=text_x1,
        r_px=r_px,
        config=rcfg,
    )
    sweep_det = SweepDetector(config=rcfg)

    latest_xy: list[tuple[float, float] | None] = [None]
    obs: list[tuple[float, float, float]] = []  # t, x_px, y_px
    iris_samples: list[IrisSample] = []
    sweeps = []
    path_online: list[int | None] = []
    blink_events_t: list[float] = []
    probes: list[dict] = []
    t0 = 0.0

    def sample_fn():
        return latest_xy[0]

    try:
        hub.start()
        with EyeTracker(
            eye_cfg,
            gaze_model=gaze_model,
            subject_id=args.subject,
            source=f"camera:{args.camera}",
        ) as et:

            def pump():
                item = hub.latest_for_eye()
                if item is None:
                    return None
                rgb, t_abs = item
                state = et.process(rgb, t_abs)
                latest_xy[0] = state.gaze.screen_xy
                return state

            print("一点漂移校正…")
            while hub.latest_for_eye() is None:
                time.sleep(0.01)
            pred = run_recenter(
                cv2=cv2,
                win=win,
                sw=sw,
                sh=sh,
                duration_s=rcfg.recenter_s,
                sample_fn=lambda: (pump() and latest_xy[0]) or latest_xy[0],
            )
            if pred is not None:
                dx, dy = apply_recenter_offset(gaze_model, pred)
                print(f"Recenter offset: dx={dx:.4f} dy={dy:.4f}")

            print("Reading — press q to finish")
            t0 = time.monotonic()
            next_probe = t0 + rcfg.probe_interval_s if args.probes else None
            duration = args.duration

            while True:
                now = time.monotonic()
                if duration is not None and (now - t0) >= duration:
                    break
                state = pump()
                canvas = layout.image_bgr.copy()
                # highlight current paragraph
                cur = tracker_hmm.current
                if cur is not None and 0 <= cur < len(paras):
                    p = paras[cur]
                    cv2.rectangle(
                        canvas,
                        (int(p.x0), int(p.y0)),
                        (int(p.x1), int(p.y1)),
                        (180, 220, 180),
                        2,
                    )
                draw_text(
                    canvas,
                    f"para={cur if cur is not None else '∅'}  sweeps={len(sweeps)}",
                    (20, 24),
                    font_size=18,
                    color=(80, 80, 80),
                )
                if state is not None and state.gaze.screen_xy is not None:
                    nx, ny = state.gaze.screen_xy
                    x_px, y_px = nx * sw, ny * sh
                    t_rel = now - t0
                    obs.append((t_rel, x_px, y_px))
                    iris = state.gaze.iris_rel
                    blink = False
                    if state.blink.openness is not None and state.blink.openness < 0.2:
                        blink = True
                    if state.blink.last_event is not None:
                        blink_events_t.append(state.blink.last_event.t_end)
                    if iris is not None:
                        samp = IrisSample(
                            t=t_rel,
                            iris_rel_x=float(iris[0]),
                            iris_rel_y=float(iris[1]),
                            valid=bool(state.quality.valid),
                            blink=blink,
                        )
                        iris_samples.append(samp)
                        ev = sweep_det.push(samp)
                        if ev is not None:
                            sweeps.append(ev)
                            print(f"  return-sweep @ {ev.t:.2f}s amp={ev.amplitude:.3f}")
                    cur = tracker_hmm.update(
                        t_rel,
                        x_px,
                        y_px,
                        sweep=sweeps[-1] if sweeps and abs(sweeps[-1].t - t_rel) < 0.3 else None,
                    )
                    path_online.append(cur)
                    sx, sy = int(nx * sw), int(ny * sh)
                    cv2.circle(canvas, (sx, sy), 8, (0, 180, 255), 2)

                # Mind-wander probe
                if next_probe is not None and now >= next_probe:
                    draw_text(
                        canvas,
                        "刚才在走神吗？ [y/n]",
                        (sw // 2 - 120, sh // 2),
                        font_size=28,
                        color=(0, 0, 220),
                    )
                    cv2.imshow(win, canvas)
                    answered = None
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and answered is None:
                        key = cv2.waitKey(50) & 0xFF
                        if key in (ord("y"), ord("Y")):
                            answered = True
                        elif key in (ord("n"), ord("N")):
                            answered = False
                        elif key in (27, ord("q")):
                            answered = False
                            break
                    probes.append(
                        {
                            "t": now - t0,
                            "wandering": answered,
                        }
                    )
                    next_probe = now + rcfg.probe_interval_s
                    continue

                cv2.imshow(win, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break

            # End drift check
            gaze_model.clear_recenter()
            run_recenter(
                cv2=cv2,
                win=win,
                sw=sw,
                sh=sh,
                duration_s=rcfg.recenter_s,
                sample_fn=lambda: (pump() and latest_xy[0]) or latest_xy[0],
                label="结束校正",
            )
    finally:
        hub.stop()
        cv2.destroyAllWindows()

    obs_times = [o[0] for o in obs]
    path = viterbi_path(
        obs,
        paras,
        text_x0=text_x0,
        text_x1=text_x1,
        r_px=r_px,
        config=rcfg,
        sweep_times=[s.t for s in sweeps],
    )

    # crude +x slope flags every ~1s for mind-wander
    slope_flags: list[tuple[float, bool]] = []
    for i in range(0, len(iris_samples), 15):
        chunk = iris_samples[i : i + 30]
        if len(chunk) < 5:
            continue
        xs = np.array([s.iris_rel_x for s in chunk])
        ts = np.array([s.t for s in chunk])
        t0c = ts - ts.mean()
        if np.allclose(t0c, 0):
            slope_flags.append((float(ts.mean()), False))
        else:
            slope = float(np.dot(t0c, xs - xs.mean()) / np.dot(t0c, t0c))
            slope_flags.append((float(ts.mean()), slope > 0))

    # blink rate series (per-minute rolling rough)
    blink_rates: list[tuple[float, float]] = []
    for t in obs_times[::30]:
        n = sum(1 for bt in blink_events_t if t - 60 <= bt <= t)
        blink_rates.append((t, float(n)))

    report = reading_metrics(
        path,
        obs_times,
        paras,
        sweeps,
        config=rcfg,
        blink_rates=blink_rates,
        iris_x_slope_ok=slope_flags,
    )
    print(
        f"WPM={report.wpm}  sweeps={report.n_sweeps}  "
        f"regressions={report.n_regressions}  skips={report.n_skips}  "
        f"mind_wander={len(report.mind_wander)}"
    )

    if session_dir:
        # gaze.csv
        import csv

        with (session_dir / "gaze.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "x_px", "y_px", "para_viterbi", "para_online"])
            for i, (t, x, y) in enumerate(obs):
                pv = path[i] if i < len(path) else ""
                po = path_online[i] if i < len(path_online) else ""
                w.writerow([f"{t:.4f}", f"{x:.2f}", f"{y:.2f}", pv, po])
        with (session_dir / "sweeps.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "amplitude"])
            for s in sweeps:
                w.writerow([f"{s.t:.4f}", f"{s.amplitude:.5f}"])
        with (session_dir / "paragraphs.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["index", "dwell_s", "visits", "n_sweeps", "n_lines", "completion", "completed"]
            )
            for p in report.paragraphs:
                w.writerow(
                    [
                        p.index,
                        f"{p.dwell_s:.3f}",
                        p.visits,
                        p.n_sweeps,
                        p.n_lines_layout,
                        f"{p.completion:.3f}",
                        int(p.completed),
                    ]
                )
        (session_dir / "layout.json").write_text(
            json.dumps(layout.to_dict(), indent=2, ensure_ascii=False)
        )
        summary = {
            "schema": "reading_summary_v0",
            "subject": args.subject,
            "text": str(args.text),
            "val_err_deg": val_err,
            "r_px": r_px,
            "report": report.to_dict(),
            "probes": probes,
            "fusion_config": fusion_cfg.to_dict(),
        }
        (session_dir / "reading_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False)
        )
        (session_dir / "meta.json").write_text(
            json.dumps(
                {
                    "kind": "reading",
                    "subject": args.subject,
                    "n_obs": len(obs),
                    "n_paragraphs": len(paras),
                },
                indent=2,
            )
        )
        print(f"Wrote {session_dir / 'reading_summary.json'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
