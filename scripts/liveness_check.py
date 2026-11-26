#!/usr/bin/env python3
"""A8 liveness check: Lissajous follow + blink prompts + pulse (§13).

Research prototype only — not identity authentication; limited threat model.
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
    p = argparse.ArgumentParser(description="Liveness challenge (A8).")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--subject", default="self")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--fusion-config", type=Path, default=None)
    p.add_argument("--no-gaze-model", action="store_true")
    p.add_argument("--no-record", action="store_true")
    return p.parse_args()


def _run_once(
    *,
    hub,
    et,
    stream,
    gaze_model,
    cv2,
    win,
    sw,
    sh,
    lcfg,
) -> dict:
    from apps.liveness.challenge import ChallengeRecorder, ChallengeSample, make_challenge
    from apps.liveness.checks import evaluate_liveness
    from apps.ui.text import draw_text

    plan = make_challenge(lcfg)
    rec = ChallengeRecorder(plan)
    t0 = time.monotonic()
    last_blink_key = None

    print(
        f"Challenge {plan.total_s:.0f}s  "
        f"follow={plan.follow_s:.0f}s  blinks={len(plan.blink_prompts)}"
    )

    while True:
        now = time.monotonic()
        t = now - t0
        if t >= plan.total_s:
            break
        item = hub.latest_for_eye()
        if item is None:
            time.sleep(0.002)
            continue
        rgb, t_abs = item
        state = et.process(rgb, t_abs)

        face = bool(state.quality.valid)
        tgt = plan.target_xy(t)
        gaze_x = gaze_y = None
        if gaze_model is not None and state.gaze.screen_xy is not None:
            gaze_x, gaze_y = state.gaze.screen_xy
        elif state.gaze.iris_rel is not None:
            ix, iy = state.gaze.iris_rel
            yaw = state.pose.yaw if state.pose.ok else 0.0
            pitch = state.pose.pitch if state.pose.ok else 0.0
            gaze_x = 0.5 + float(ix) - 0.01 * yaw
            gaze_y = 0.5 + float(iy) - 0.01 * pitch

        blink_start = None
        if state.blink.last_event is not None:
            ev = state.blink.last_event
            key = (ev.t_start, ev.t_end, ev.kind)
            if key != last_blink_key:
                last_blink_key = key
                blink_start = t

        rec.push(
            ChallengeSample(
                t=t,
                target_x=None if tgt is None else tgt[0],
                target_y=None if tgt is None else tgt[1],
                gaze_x=gaze_x,
                gaze_y=gaze_y,
                face_present=face,
                blink_start_t=blink_start,
            )
        )

        canvas = np.zeros((sh, sw, 3), dtype=np.uint8)
        canvas[:] = (30, 30, 32)
        phase = plan.phase_name(t)
        draw_text(canvas, f"{phase}  {t:.1f}/{plan.total_s:.0f}s", (30, 40), font_size=22)
        if phase == "prepare":
            draw_text(canvas, "请正视屏幕", (sw // 2 - 80, sh // 2), font_size=28)
        if tgt is not None:
            cx, cy = int(tgt[0] * sw), int(tgt[1] * sh)
            cv2.circle(canvas, (cx, cy), 18, (0, 220, 255), -1)
            draw_text(canvas, "请追随圆点", (30, 80), font_size=20)
        if plan.active_blink_prompt(t) is not None:
            draw_text(
                canvas,
                "请眨眼",
                (sw // 2 - 60, sh // 2 + 80),
                font_size=36,
                color=(0, 0, 255),
            )
        if gaze_x is not None and gaze_y is not None:
            cv2.circle(
                canvas, (int(gaze_x * sw), int(gaze_y * sh)), 8, (180, 180, 180), 2
            )
        cv2.imshow(win, canvas)
        if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
            break

    # Pulse presence via open-rppg HR (short window; existence only)
    time.sleep(0.2)
    hr = sqi = None
    try:
        result = stream.hr()
        if result:
            hr = result.get("hr")
            sqi = result.get("SQI", result.get("sqi"))
    except Exception as exc:
        print(f"HR estimate failed: {exc}")

    result = evaluate_liveness(rec, hr=hr, sqi=sqi, config=lcfg)
    return {
        "result": result.to_dict(),
        "plan": {
            "freq_x": plan.freq_x,
            "freq_y": plan.freq_y,
            "n_blink_prompts": len(plan.blink_prompts),
            "blink_times": [p.t for p in plan.blink_prompts],
        },
        "n_samples": len(rec.samples),
    }


def main() -> int:
    args = parse_args()
    import cv2

    from apps.ui.fullscreen import open_fullscreen, screen_size
    from eye.calibration import GazeModel
    from eye.config import EyeConfig
    from eye.paths import gaze_model_path, landmarker_model_path
    from eye.tracker import EyeTracker
    from fusion.capture import CaptureHub
    from fusion.config import FusionConfig
    from fusion.paths import new_session_dir
    from fusion.rppg_stream import RppgStream

    if not landmarker_model_path().is_file():
        print(f"Missing landmarker: {landmarker_model_path()}", file=sys.stderr)
        return 1

    eye_cfg = EyeConfig.load(args.config) if args.config else EyeConfig()
    fusion_cfg = (
        FusionConfig.load(args.fusion_config) if args.fusion_config else FusionConfig()
    )
    lcfg = fusion_cfg.liveness

    gaze_model = None
    gpath = gaze_model_path(args.subject)
    if not args.no_gaze_model and gpath.is_file():
        gaze_model = GazeModel.load(gpath)
        print(f"Using gaze model: {gpath}")
    else:
        print("No gaze model — using iris_rel proxy for follow check")

    session_dir = None if args.no_record else new_session_dir(args.subject, "liveness")
    if session_dir:
        print(f"Session dir: {session_dir}")

    hub = CaptureHub(args.camera, fusion_cfg)
    stream = RppgStream(config=fusion_cfg)
    rppg_q = hub.subscribe_all_frames()
    stream.attach_queue(rppg_q)

    sw, sh = screen_size(cv2)
    win = open_fullscreen(cv2, "liveness")
    attempt = 0
    outcomes = []
    try:
        hub.start()
        # sync session clocks
        t_abs0 = None
        for _ in range(200):
            item = hub.latest_for_eye()
            if item is not None:
                t_abs0 = item[1]
                break
            time.sleep(0.01)
        if t_abs0 is None:
            print("No camera frames.", file=sys.stderr)
            return 1
        stream.start(session_t0=t_abs0)
        with EyeTracker(
            eye_cfg,
            gaze_model=gaze_model,
            subject_id=args.subject,
            source=f"camera:{args.camera}",
        ) as et:
            while attempt <= lcfg.max_retries:
                print(f"\n=== Attempt {attempt + 1} ===")
                out = _run_once(
                    hub=hub,
                    et=et,
                    stream=stream,
                    gaze_model=gaze_model,
                    cv2=cv2,
                    win=win,
                    sw=sw,
                    sh=sh,
                    lcfg=lcfg,
                )
                outcomes.append(out)
                passed = out["result"]["passed"]
                print(
                    f"{'PASS' if passed else 'FAIL'}  "
                    f"reasons={out['result']['reasons']}  "
                    f"corr=({out['result']['follow_corr_x']}, {out['result']['follow_corr_y']})  "
                    f"HR={out['result']['hr']} SQI={out['result']['sqi']}"
                )
                if passed:
                    break
                attempt += 1
                if attempt <= lcfg.max_retries:
                    print("Retrying…")
                    time.sleep(1.0)
    finally:
        try:
            stream.stop()
        except Exception:
            pass
        hub.stop()
        cv2.destroyAllWindows()

    final = outcomes[-1]["result"]["passed"] if outcomes else False
    if session_dir:
        (session_dir / "liveness_result.json").write_text(
            json.dumps(
                {
                    "schema": "liveness_v0",
                    "subject": args.subject,
                    "passed": final,
                    "attempts": outcomes,
                    "disclaimer": "Research prototype; not for authentication.",
                },
                indent=2,
            )
        )
        print(f"Wrote {session_dir / 'liveness_result.json'}")

    return 0 if final else 2


if __name__ == "__main__":
    raise SystemExit(main())
