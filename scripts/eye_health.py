#!/usr/bin/env python3
"""A3 always-on eye-health assistant (low-power duty cycle).

Research prototype only — not a medical device. Press q to quit (with --preview).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_vendor = ROOT / ".vendor"
if _vendor.is_dir() and str(_vendor) not in sys.path:
    sys.path.insert(0, str(_vendor))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local eye-health assistant.")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--subject", default="self")
    p.add_argument("--config", type=Path, default=None, help="EyeConfig")
    p.add_argument("--fusion-config", type=Path, default=None)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--no-notify", action="store_true")
    p.add_argument("--no-gaze-model", action="store_true")
    return p.parse_args()


def _health_dir(subject: str) -> Path:
    from fusion.paths import subject_dir

    d = subject_dir(subject) / "health"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _prune_old(health_dir: Path, retention_days: int) -> None:
    cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
    for p in health_dir.glob("health_minutes_*.csv"):
        try:
            day = p.stem.replace("health_minutes_", "")
            dt = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            if dt < cutoff:
                p.unlink(missing_ok=True)
        except Exception:
            pass
    for p in health_dir.glob("daily_*.json"):
        try:
            day = p.stem.replace("daily_", "")
            dt = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            if dt < cutoff:
                p.unlink(missing_ok=True)
        except Exception:
            pass


def _append_minute(path: Path, row: dict) -> None:
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "minute",
                "on_screen_s",
                "blink_rate",
                "partial_ratio",
                "distance_cm",
                "alerts",
            ],
        )
        if write_header:
            w.writeheader()
        w.writerow(row)


def main() -> int:
    args = parse_args()
    import cv2

    from apps.eye_health.blink_health import BlinkHealthMonitor
    from apps.eye_health.distance import DistanceMonitor
    from apps.eye_health.scheduler import HealthScheduler
    from apps.eye_health.screen_time import ScreenTimeTracker
    from apps.ui.notify import notify
    from eye.calibration import GazeModel
    from eye.config import EyeConfig
    from eye.paths import gaze_model_path, landmarker_model_path
    from eye.tracker import EyeTracker
    from fusion.baseline import PersonalBaseline
    from fusion.capture import CaptureHub
    from fusion.config import FusionConfig

    eye_cfg = EyeConfig.load(args.config) if args.config else EyeConfig()
    fusion_cfg = (
        FusionConfig.load(args.fusion_config) if args.fusion_config else FusionConfig()
    )
    hcfg = fusion_cfg.health

    if not landmarker_model_path().is_file():
        print(f"Missing landmarker: {landmarker_model_path()}", file=sys.stderr)
        return 1

    health_dir = _health_dir(args.subject)
    _prune_old(health_dir, hcfg.retention_days)
    print(f"Eye-health data → {health_dir} (retain {hcfg.retention_days} days)")
    print("Research prototype only — camera stays on while this process runs.")
    if not args.no_notify:
        print("macOS notifications enabled (disable with --no-notify).")

    gaze_model = None
    gpath = gaze_model_path(args.subject)
    if not args.no_gaze_model and gpath.is_file():
        gaze_model = GazeModel.load(gpath)

    baseline = PersonalBaseline.load(args.subject, config=fusion_cfg)
    sched = HealthScheduler(hcfg)
    screen = ScreenTimeTracker(hcfg)
    blink_mon = BlinkHealthMonitor(hcfg)
    # Seed blink baseline from personal baseline if available
    z = baseline._stats_for("blink_rate")
    if z is not None:
        blink_mon.set_baseline_rate(z.median)
    dist_mon = DistanceMonitor(hcfg)

    hub = CaptureHub(args.camera, fusion_cfg)
    alerts_today: dict[str, int] = {}
    minute_on_s = 0.0
    minute_blinks = 0
    minute_partial = 0
    minute_dists: list[float] = []
    cur_minute = None
    day = date.today().isoformat()

    def fire(kind: str, message: str) -> None:
        alerts_today[kind] = alerts_today.get(kind, 0) + 1
        print(f"[{kind}] {message}")
        if not args.no_notify:
            notify("用眼健康", message)

    try:
        hub.start()
        with EyeTracker(
            eye_cfg,
            gaze_model=gaze_model,
            subject_id=args.subject,
            source=f"camera:{args.camera}",
        ) as tracker:
            while True:
                item = hub.latest_for_eye()
                if item is None:
                    if args.preview and (cv2.waitKey(1) & 0xFF == ord("q")):
                        break
                    time.sleep(0.002)
                    continue
                rgb, t_abs = item
                # Relative time from start
                if not hasattr(main, "_t0"):
                    main._t0 = t_abs  # type: ignore[attr-defined]
                t = t_abs - main._t0  # type: ignore[attr-defined]

                face_hint = True  # updated after process
                sch = sched.update(t, face_present=face_hint)
                if not sched.should_process_frame(t, sch):
                    if args.preview and (cv2.waitKey(1) & 0xFF == ord("q")):
                        break
                    continue

                state = tracker.process(rgb, t_abs)
                # Rebase to session-relative for health modules
                state.t = t
                face_present = state.quality.valid or (
                    getattr(state, "_landmarks", None) is not None
                    and getattr(state._landmarks, "face_present", False)  # type: ignore[attr-defined]
                )
                sch = sched.update(t, face_present=bool(face_present))

                # Screen time always
                rest = screen.update(state, pitch_baseline=dist_mon.pitch_baseline)
                if rest is not None:
                    fire(rest.kind, rest.message)

                # Distance / posture
                dalert = dist_mon.update(
                    state,
                    canthal_px_ref=gaze_model.canthal_px_ref if gaze_model else None,
                    distance_calib_cm=gaze_model.distance_cm if gaze_model else None,
                    image_width_px=float(rgb.shape[1]),
                )
                if dalert is not None:
                    fire(dalert.kind, dalert.message)

                # Blinks only in sample mode (or always if preview for simplicity)
                if sch.process_blinks or args.preview:
                    if state.blink.last_event is not None:
                        ev = state.blink.last_event
                        blink_mon.observe_blink(ev.t_end, ev.kind)
                        minute_blinks += 1
                        if ev.kind == "partial":
                            minute_partial += 1
                    balert = blink_mon.update(t)
                    if balert is not None:
                        fire(balert.kind, balert.message)

                if screen.looking_on_screen:
                    # approximate: accumulate based on scheduler dt
                    minute_on_s += 1.0 / max(sch.target_fps, 1.0)
                if dist_mon.last_distance_cm is not None:
                    minute_dists.append(dist_mon.last_distance_cm)

                # Per-minute rollup
                minute_key = datetime.now().strftime("%Y-%m-%dT%H:%M")
                if cur_minute is None:
                    cur_minute = minute_key
                elif minute_key != cur_minute:
                    import numpy as np

                    path = health_dir / f"health_minutes_{day}.csv"
                    _append_minute(
                        path,
                        {
                            "minute": cur_minute,
                            "on_screen_s": f"{minute_on_s:.1f}",
                            "blink_rate": f"{60.0 * minute_blinks / 60.0:.2f}",
                            "partial_ratio": (
                                f"{minute_partial / max(minute_blinks, 1):.2f}"
                            ),
                            "distance_cm": (
                                f"{float(np.mean(minute_dists)):.1f}"
                                if minute_dists
                                else ""
                            ),
                            "alerts": json.dumps(alerts_today),
                        },
                    )
                    minute_on_s = 0.0
                    minute_blinks = 0
                    minute_partial = 0
                    minute_dists = []
                    cur_minute = minute_key
                    if date.today().isoformat() != day:
                        # day rollover → write daily summary
                        daily = {
                            "date": day,
                            "rest_completed": screen.rest_completed,
                            "alerts": alerts_today,
                            "disclaimer": "research prototype, not a medical device",
                        }
                        (health_dir / f"daily_{day}.json").write_text(
                            json.dumps(daily, indent=2)
                        )
                        day = date.today().isoformat()
                        alerts_today = {}

                if args.preview:
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    from apps.ui.text import draw_text

                    draw_text(
                        bgr,
                        f"模式 {sch.mode}  屏上 {screen.on_screen_accum_s/60:.1f}min  "
                        f"距 {dist_mon.last_distance_cm or float('nan'):.0f}cm",
                        (20, 30),
                        font_size=20,
                    )
                    cv2.imshow("Eye health", bgr)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        hub.stop()
        if args.preview:
            cv2.destroyAllWindows()
        daily = {
            "date": day,
            "rest_completed": screen.rest_completed,
            "alerts": alerts_today,
            "disclaimer": "research prototype, not a medical device",
        }
        (health_dir / f"daily_{day}.json").write_text(json.dumps(daily, indent=2))
        print(f"Saved daily summary: {health_dir / f'daily_{day}.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(130)
