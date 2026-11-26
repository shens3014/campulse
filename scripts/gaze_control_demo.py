#!/usr/bin/env python3
"""A7 gaze control demo: dwell selection / free-gaze false triggers / auto-scroll.

Research prototype only — not a medical device.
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
_vendor = ROOT / ".vendor"
if _vendor.is_dir() and str(_vendor) not in sys.path:
    sys.path.insert(0, str(_vendor))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gaze interaction demo (A7).")
    p.add_argument("--subject", default="self")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--fusion-config", type=Path, default=None)
    p.add_argument(
        "--confirm",
        choices=["none", "blink"],
        default="none",
        help="dwell only, or dwell + intentional blink confirm",
    )
    p.add_argument("--system-actions", action="store_true")
    p.add_argument("--page", type=int, default=0, help="1/2/3 to run a single page")
    p.add_argument("--no-record", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import cv2

    from apps.aoi.grid import error_radius_px
    from apps.interact.actions import AutoScroller, AwayPause, maybe_sleep_display
    from apps.interact.blink_commands import BlinkCommandDetector
    from apps.interact.dwell import DwellClicker, make_targets
    from apps.reading.layout import layout_text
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
    from fusion.config import FusionConfig, ReadingConfig
    from fusion.paths import new_session_dir

    gpath = gaze_model_path(args.subject)
    if not gpath.is_file():
        print(f"Missing gaze model: {gpath}", file=sys.stderr)
        return 3
    if not landmarker_model_path().is_file():
        print(f"Missing landmarker", file=sys.stderr)
        return 1

    eye_cfg = EyeConfig.load(args.config) if args.config else EyeConfig()
    fusion_cfg = (
        FusionConfig.load(args.fusion_config) if args.fusion_config else FusionConfig()
    )
    icfg = fusion_cfg.interact
    gaze_model = GazeModel.load(gpath)
    val_err = gaze_model.val_err_deg
    if val_err is None or val_err > icfg.calib_max_err_deg:
        print(f"Calibration not ready (val_err={val_err})", file=sys.stderr)
        return 3

    session_dir = None if args.no_record else new_session_dir(args.subject, "interact")
    if session_dir:
        print(f"Session dir: {session_dir}")

    hub = CaptureHub(args.camera, fusion_cfg)
    sw, sh = screen_size(cv2)
    win = open_fullscreen(cv2, "interact")
    try:
        rect = cv2.getWindowImageRect(win)
        if rect[2] > 100 and rect[3] > 100:
            sw, sh = int(rect[2]), int(rect[3])
    except Exception:
        pass

    targets = make_targets(
        (sw, sh),
        theta_deg=float(val_err),
        distance_cm=gaze_model.distance_cm,
        config=icfg,
        ppi=fusion_cfg.aoi.ppi,
    )
    print(f"Targets: {len(targets)}  confirm={args.confirm}")

    results: dict = {"pages": {}, "confirm": args.confirm}

    latest_xy: list[tuple[float, float] | None] = [None]
    no_face_since: float | None = None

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

            pred = run_recenter(
                cv2=cv2,
                win=win,
                sw=sw,
                sh=sh,
                duration_s=icfg.recenter_s,
                sample_fn=lambda: (pump() and latest_xy[0]) or latest_xy[0],
            )
            if pred is not None:
                apply_recenter_offset(gaze_model, pred)

            pages = [1, 2, 3] if args.page == 0 else [args.page]

            # ---- Page 1: selection trials ----
            if 1 in pages:
                clicker = DwellClicker(targets, icfg)
                blinks = BlinkCommandDetector(icfg)
                pending_confirm: str | None = None
                trials = []
                rng = random.Random(0)
                cue_ids = [rng.choice(targets).id for _ in range(icfg.n_selection_trials)]
                trial_i = 0
                trial_t0 = time.monotonic()
                last_t = trial_t0
                print("Page 1: selection — look at the highlighted target")
                while trial_i < len(cue_ids):
                    now = time.monotonic()
                    dt = now - last_t
                    last_t = now
                    state = pump()
                    canvas = np.zeros((sh, sw, 3), dtype=np.uint8)
                    canvas[:] = (25, 25, 28)
                    cue = cue_ids[trial_i]
                    for tgt in targets:
                        color = (60, 60, 70)
                        if tgt.id == cue:
                            color = (40, 120, 40)
                        if clicker.active_id == tgt.id:
                            color = (40, 40, 160)
                        cv2.rectangle(
                            canvas,
                            (int(tgt.x0), int(tgt.y0)),
                            (int(tgt.x1), int(tgt.y1)),
                            color,
                            -1,
                        )
                        draw_text(
                            canvas,
                            tgt.label,
                            (int(tgt.cx) - 20, int(tgt.cy)),
                            font_size=18,
                        )
                    # progress ring
                    if clicker.active_id:
                        at = next(t for t in targets if t.id == clicker.active_id)
                        pr = clicker.progress_ratio()
                        cv2.ellipse(
                            canvas,
                            (int(at.cx), int(at.cy)),
                            (40, 40),
                            0,
                            -90,
                            -90 + int(360 * pr),
                            (0, 220, 255),
                            4,
                        )
                    draw_text(
                        canvas,
                        f"Trial {trial_i+1}/{len(cue_ids)}  cue={cue}",
                        (30, 40),
                        font_size=22,
                    )
                    if state is not None and state.gaze.screen_xy is not None:
                        nx, ny = state.gaze.screen_xy
                        x, y = nx * sw, ny * sh
                        eyes_closed = (
                            state.blink.openness is not None and state.blink.openness < 0.2
                        )
                        ev = clicker.tick(now, dt, x, y, eyes_closed=eyes_closed)
                        if state.blink.last_event is not None:
                            cmd = blinks.on_blink_event(state.blink.last_event)
                        else:
                            cmd = None
                        chosen = None
                        if args.confirm == "blink":
                            if ev is not None:
                                pending_confirm = ev.target_id
                            if pending_confirm and cmd and cmd.kind == "intentional":
                                chosen = pending_confirm
                                pending_confirm = None
                        else:
                            if ev is not None:
                                chosen = ev.target_id
                        if chosen is not None:
                            ok = chosen == cue
                            latency = now - trial_t0
                            trials.append(
                                {
                                    "cue": cue,
                                    "chosen": chosen,
                                    "ok": ok,
                                    "latency_s": latency,
                                }
                            )
                            print(f"  {'OK' if ok else 'MISS'} {chosen} in {latency:.2f}s")
                            trial_i += 1
                            trial_t0 = now
                            clicker = DwellClicker(targets, icfg)
                            pending_confirm = None
                        cv2.circle(canvas, (int(x), int(y)), 10, (0, 220, 255), 2)
                    cv2.imshow(win, canvas)
                    if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                        break
                n_ok = sum(1 for t in trials if t["ok"])
                acc = n_ok / max(len(trials), 1)
                lat = float(np.mean([t["latency_s"] for t in trials])) if trials else None
                results["pages"]["selection"] = {
                    "trials": trials,
                    "accuracy": acc,
                    "mean_latency_s": lat,
                }
                print(f"Selection accuracy={acc:.0%}  mean latency={lat}")

            # ---- Page 2: free gaze false triggers ----
            if 2 in pages:
                clicker = DwellClicker(targets, icfg)
                blinks = BlinkCommandDetector(icfg)
                false_triggers = []
                t0 = time.monotonic()
                last_t = t0
                dur = icfg.free_gaze_s
                print(f"Page 2: free gaze {dur:.0f}s — try NOT to select")
                while time.monotonic() - t0 < dur:
                    now = time.monotonic()
                    dt = now - last_t
                    last_t = now
                    state = pump()
                    canvas = np.zeros((sh, sw, 3), dtype=np.uint8)
                    canvas[:] = (25, 25, 28)
                    for tgt in targets:
                        cv2.rectangle(
                            canvas,
                            (int(tgt.x0), int(tgt.y0)),
                            (int(tgt.x1), int(tgt.y1)),
                            (50, 50, 55),
                            2,
                        )
                    rem = dur - (now - t0)
                    draw_text(canvas, f"Free gaze  {rem:.0f}s", (30, 40), font_size=22)
                    if state is not None and state.gaze.screen_xy is not None:
                        nx, ny = state.gaze.screen_xy
                        x, y = nx * sw, ny * sh
                        eyes_closed = (
                            state.blink.openness is not None and state.blink.openness < 0.2
                        )
                        ev = clicker.tick(now, dt, x, y, eyes_closed=eyes_closed)
                        cmd = None
                        if state.blink.last_event is not None:
                            cmd = blinks.on_blink_event(state.blink.last_event)
                        fired = False
                        if args.confirm == "blink":
                            if ev is not None:
                                clicker._pending = ev.target_id  # type: ignore[attr-defined]
                            pending = getattr(clicker, "_pending", None)
                            if pending and cmd and cmd.kind == "intentional":
                                fired = True
                                clicker._pending = None  # type: ignore[attr-defined]
                        elif ev is not None:
                            fired = True
                        if fired:
                            false_triggers.append({"t": now - t0, "id": ev.target_id if ev else pending})
                            print(f"  FALSE TRIGGER @ {now - t0:.1f}s")
                        cv2.circle(canvas, (int(x), int(y)), 10, (0, 220, 255), 2)
                    cv2.imshow(win, canvas)
                    if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                        break
                results["pages"]["free_gaze"] = {
                    "duration_s": dur,
                    "n_false": len(false_triggers),
                    "events": false_triggers,
                }
                print(f"False triggers: {len(false_triggers)}")

            # ---- Page 3: auto-scroll reading ----
            if 3 in pages:
                sample = (
                    "自动滚动测试段落。请将视线移到页面底部以向下滚动，移到顶部以向上滚动。\n\n"
                    + ("这是用于填充页面的示例文字。" * 8 + "\n\n") * 6
                )
                layout = layout_text(
                    sample, (sw, sh * 2), config=ReadingConfig(font_size=26)
                )
                scroll_y = 0
                scroller = AutoScroller(icfg)
                away = AwayPause(icfg)
                t0 = time.monotonic()
                print("Page 3: auto-scroll — gaze bottom/top of content")
                while time.monotonic() - t0 < 60.0:
                    now = time.monotonic()
                    state = pump()
                    face = True
                    onscreen = True
                    if state is not None:
                        face = bool(state.quality.valid) or (
                            state.extras is not None and state.extras.canthal_px is not None
                        )
                        onscreen = state.gaze.direction not in ("unknown",)
                        if state.gaze.screen_xy is not None:
                            onscreen = 0.0 <= state.gaze.screen_xy[0] <= 1.0
                    paused = away.update(now, face_present=face, onscreen=onscreen)
                    no_face_since, slept = maybe_sleep_display(
                        now,
                        face_present=face,
                        enabled=args.system_actions,
                        no_face_since=no_face_since,
                        config=icfg,
                    )
                    if slept:
                        print("Display sleep triggered")
                    full = layout.image_bgr
                    fh = full.shape[0]
                    y0 = max(0, min(scroll_y, fh - sh))
                    canvas = full[y0 : y0 + sh, :sw].copy()
                    if canvas.shape[0] < sh:
                        pad = np.zeros((sh, sw, 3), dtype=np.uint8)
                        pad[: canvas.shape[0]] = canvas
                        canvas = pad
                    if paused:
                        draw_text(canvas, "已暂停（离屏）", (sw // 2 - 80, 40), font_size=24)
                    if state is not None and state.gaze.screen_xy is not None and not paused:
                        nx, ny = state.gaze.screen_xy
                        ev = scroller.update(now, ny)
                        if ev is not None:
                            delta = int(sh / 3)
                            if ev.direction == "down":
                                scroll_y = min(fh - sh, scroll_y + delta)
                            else:
                                scroll_y = max(0, scroll_y - delta)
                            print(f"  scroll {ev.direction} → {scroll_y}")
                        cv2.circle(
                            canvas, (int(nx * sw), int(ny * sh)), 10, (0, 220, 255), 2
                        )
                    draw_text(canvas, f"scroll_y={scroll_y}", (20, 30), font_size=18)
                    cv2.imshow(win, canvas)
                    if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                        break
                results["pages"]["scroll"] = {"ok": True}

    finally:
        hub.stop()
        cv2.destroyAllWindows()

    if session_dir:
        (session_dir / "interact_summary.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False)
        )
        print(f"Wrote {session_dir / 'interact_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
