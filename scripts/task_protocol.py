#!/usr/bin/env python3
"""A4 task protocol: rest / n-back / arithmetic with mid-gray UI (§9.4).

Runs eye + rPPG capture in parallel, writes task_results.json + fusion session files.
Research prototype only — not a medical device.
"""

from __future__ import annotations

import argparse
import json
import random
import string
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
    p = argparse.ArgumentParser(description="Cognitive load task protocol.")
    p.add_argument("--subject", default="self")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--fusion-config", type=Path, default=None)
    p.add_argument(
        "--blocks",
        default="rest,0back,2back,arith,rest",
        help="Comma list: rest,0back,2back,arith[,video]",
    )
    p.add_argument("--block-s", type=float, default=None)
    p.add_argument("--no-gaze-model", action="store_true")
    p.add_argument("--experimental", action="store_true", help="Enable pupil features")
    return p.parse_args()


GRAY = (128, 128, 128)


def _canvas(sw: int, sh: int, text: str, sub: str = "") -> np.ndarray:
    import cv2

    img = np.full((sh, sw, 3), GRAY, dtype=np.uint8)
    cv2.putText(img, text, (sw // 2 - 20 * len(text) // 2, sh // 2), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (40, 40, 40), 3)
    if sub:
        cv2.putText(img, sub, (40, sh - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 60), 1)
    return img


def _probe_screen(win: str, cv2) -> tuple[int, int]:
    blank = np.full((1080, 1920, 3), GRAY, dtype=np.uint8)
    cv2.imshow(win, blank)
    cv2.waitKey(50)
    sw, sh = 1920, 1080
    try:
        rect = cv2.getWindowImageRect(win)
        if rect[2] > 100 and rect[3] > 100:
            sw, sh = int(rect[2]), int(rect[3])
    except Exception:
        pass
    return sw, sh


def _nasa_tlx(win: str, sw: int, sh: int, cv2) -> dict[str, float] | None:
    """Simplified NASA-TLX: 6 dims 0–10 via keys, stored as 0–100."""
    dims = [
        "mental",
        "physical",
        "temporal",
        "performance",
        "effort",
        "frustration",
    ]
    scores: dict[str, float] = {}
    for dim in dims:
        buf = ""
        while True:
            img = _canvas(sw, sh, f"{dim}: {buf or '?'}", "type 0-10 then Enter; Esc skip")
            cv2.imshow(win, img)
            key = cv2.waitKey(0) & 0xFF
            if key == 27:
                return None
            if key in (13, 10):
                try:
                    v = int(buf)
                    if 0 <= v <= 10:
                        scores[dim] = float(v * 10)
                        break
                except ValueError:
                    buf = ""
                continue
            if key in (8, 127):
                buf = buf[:-1]
                continue
            if ord("0") <= key <= ord("9"):
                buf += chr(key)
                if len(buf) > 2:
                    buf = buf[-2:]
    scores["raw_tlx"] = float(np.mean(list(scores.values())))
    return scores


def _run_rest(win, sw, sh, duration_s, cv2) -> dict:
    t0 = time.monotonic()
    while time.monotonic() - t0 < duration_s:
        rem = duration_s - (time.monotonic() - t0)
        img = np.full((sh, sw, 3), GRAY, dtype=np.uint8)
        cx, cy = sw // 2, sh // 2
        cv2.line(img, (cx - 30, cy), (cx + 30, cy), (50, 50, 50), 2)
        cv2.line(img, (cx, cy - 30), (cx, cy + 30), (50, 50, 50), 2)
        cv2.putText(
            img,
            f"REST  {rem:.0f}s",
            (40, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (70, 70, 70),
            2,
        )
        cv2.imshow(win, img)
        if cv2.waitKey(16) & 0xFF == 27:
            break
    return {"n_trials": 0, "correct": 0, "rt_ms": []}


def main() -> int:
    args = parse_args()
    import cv2

    from eye.calibration import GazeModel
    from eye.config import EyeConfig
    from eye.paths import gaze_model_path, landmarker_model_path
    from eye.summary import write_frames_csv
    from eye.tracker import EyeTracker
    from fusion.artifacts import artifact_intervals, write_mask_csv
    from fusion.baseline import PersonalBaseline
    from fusion.capture import CaptureHub
    from fusion.config import FusionConfig
    from fusion.gated_hr import GatedHRTracker
    from fusion.io import write_hr_windows_csv
    from fusion.labels import LabelStore
    from fusion.motion import compute_motion
    from fusion.paths import new_session_dir
    from fusion.rppg_stream import RppgStream
    from fusion.states.fatigue import FatigueModel
    from fusion.states.load import LoadModel
    from fusion.timeline import Timeline
    from fusion.types import TimelineEvent
    from fusion.windows import WindowFeatureEngine

    eye_cfg = EyeConfig.load(args.config) if args.config else EyeConfig()
    eye_cfg.experimental = bool(args.experimental)
    fusion_cfg = (
        FusionConfig.load(args.fusion_config) if args.fusion_config else FusionConfig()
    )
    if args.block_s is not None:
        fusion_cfg.load.block_s = float(args.block_s)

    if not landmarker_model_path().is_file():
        print(f"Missing landmarker: {landmarker_model_path()}", file=sys.stderr)
        return 1

    gaze_model = None
    gpath = gaze_model_path(args.subject)
    if not args.no_gaze_model and gpath.is_file():
        gaze_model = GazeModel.load(gpath)

    blocks = [b.strip() for b in args.blocks.split(",") if b.strip()]
    # Randomize after first rest
    if blocks and blocks[0] == "rest" and len(blocks) > 2 and blocks[-1] == "rest":
        mid = blocks[1:-1]
        random.shuffle(mid)
        blocks = [blocks[0]] + mid + [blocks[-1]]
    elif len(blocks) > 1:
        first, rest = blocks[0], blocks[1:]
        random.shuffle(rest)
        blocks = [first] + rest

    session_dir = new_session_dir(args.subject, "task")
    print(f"Session: {session_dir}")
    print(f"Blocks: {blocks}")
    print("Mid-gray UI. Esc skips current block. Research prototype only.")

    win = "task_protocol"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    sw, sh = _probe_screen(win, cv2)

    hub = CaptureHub(args.camera, fusion_cfg)
    q = hub.subscribe_all_frames()
    stream = RppgStream(config=fusion_cfg)
    stream.attach_queue(q)
    timeline = Timeline(fusion_cfg)
    win_engine = WindowFeatureEngine(fusion_cfg)
    baseline = PersonalBaseline.load(args.subject, config=fusion_cfg)
    fatigue_model = FatigueModel(fusion_cfg)
    load_model = LoadModel(fusion_cfg)
    labels = LabelStore(session_dir / "labels.jsonl")
    hr_tracker = GatedHRTracker(fusion_cfg)

    eye_frames = []
    window_rows = []
    hr_rows = []
    task_results = {"blocks": [], "order": blocks}
    current_block = None
    block_t0 = 0.0

    def pump(tracker: EyeTracker) -> None:
        """Drain a few camera frames into timeline while UI runs."""
        for _ in range(3):
            item = hub.latest_for_eye()
            if item is None:
                break
            rgb, t_abs = item
            state = tracker.process(rgb, t_abs)
            timeline.add_eye(state, state.extras)
            if state.blink.last_event is not None:
                ev = state.blink.last_event
                timeline.add_event(
                    TimelineEvent(
                        t=ev.t_end,
                        kind="blink",
                        payload={
                            "t_start": ev.t_start,
                            "t_end": ev.t_end,
                            "duration_s": ev.duration_s,
                            "kind": ev.kind,
                            "opening_s": ev.opening_s,
                        },
                    )
                )
            eye_frames.append(state)
            chunk = stream.pull_bvp()
            if chunk is not None:
                timeline.add_bvp(chunk)
            te = timeline.rel(t_abs)
            feats = win_engine.step(timeline, te)
            if feats is not None:
                rest = current_block == "rest"
                baseline.observe(feats, rest=rest)
                fat = fatigue_model.estimate(feats, baseline)
                load = load_model.estimate(
                    feats, baseline, face_present=state.quality.valid
                )
                row = feats.to_flat()
                row["fatigue_value"] = fat.value
                row["fatigue_level"] = fat.level
                row["fatigue_conf"] = fat.confidence
                row["engagement_z"] = load.engagement_z
                row["load_z"] = load.load_z
                row["load_label"] = load.label
                row["load_conf"] = load.load_conf
                row["task_block"] = current_block
                window_rows.append(row)
            if timeline.n_bvp >= 60:
                bvp_win = timeline.bvp_slice(max(0.0, te - 10.0), te + 1e-3)
                eye_win = timeline.eye_slice(max(0.0, te - 15.0), te + 1e-3)
                report = artifact_intervals(eye_win, config=fusion_cfg)
                g = hr_tracker.estimate(bvp_win, report.mask, t_end=te)
                hr_rows.append(
                    {
                        "t": f"{te:.3f}",
                        "hr_raw": "" if g.hr_raw is None else f"{g.hr_raw:.3f}",
                        "sqi_raw": "" if g.sqi_raw is None else f"{g.sqi_raw:.4f}",
                        "hr_gated": "" if g.hr is None else f"{g.hr:.3f}",
                        "sqi_gated": "" if g.sqi is None else f"{g.sqi:.4f}",
                        "coverage": f"{g.coverage:.4f}",
                        "method": g.method,
                        "rmssd": "",
                        "sdnn": "",
                        "n_clean_ibi": "",
                    }
                )

    try:
        hub.start()
        for _ in range(200):
            item = hub.latest_for_eye()
            if item is not None:
                timeline.set_t0(item[1])
                stream.session_t0 = item[1]
                break
            time.sleep(0.01)
        else:
            print("No camera.", file=sys.stderr)
            return 1
        stream.start(session_t0=timeline.t0)
        baseline.start_session(0.0)

        with EyeTracker(
            eye_cfg,
            gaze_model=gaze_model,
            subject_id=args.subject,
            source=f"camera:{args.camera}",
        ) as tracker:
            isi = fusion_cfg.load.stim_isi_s
            for name in blocks:
                current_block = name
                block_t0 = timeline.rel(time.monotonic()) if timeline.t0 else 0.0
                # Use session-relative from tracker
                block_t0 = eye_frames[-1].t if eye_frames else 0.0
                labels.add_task(block_t0, name, phase="start")
                timeline.add_event(
                    TimelineEvent(
                        t=block_t0,
                        kind="task",
                        payload={"value": name, "phase": "start"},
                    )
                )
                print(f"=== {name} ===")
                dur = (
                    fusion_cfg.load.recovery_s
                    if name == "rest" and task_results["blocks"]
                    and name == blocks[-1]
                    else fusion_cfg.load.block_s
                )
                if name == "rest":
                    # first rest 3min, final recovery uses recovery_s if last
                    if name == blocks[-1] and len(blocks) > 1:
                        dur = fusion_cfg.load.recovery_s
                    stats = _run_rest(win, sw, sh, dur, cv2)
                elif name == "0back":
                    # interleaved pump: run nback but also pump between frames via waitKey loop inside — call pump in a thread? 
                    # Simpler: monkey-patch by running shorter slices
                    stats = _run_nback_with_pump(win, sw, sh, dur, 0, isi, cv2, lambda: pump(tracker))
                elif name == "2back":
                    stats = _run_nback_with_pump(win, sw, sh, dur, 2, isi, cv2, lambda: pump(tracker))
                elif name in ("arith", "arithmetic"):
                    stats = _run_arith_with_pump(win, sw, sh, dur, cv2, lambda: pump(tracker))
                elif name == "video":
                    stats = _run_rest(win, sw, sh, dur, cv2)  # placeholder calm screen
                else:
                    print(f"Unknown block {name}, skipping")
                    continue

                # Drain capture during TLX
                for _ in range(10):
                    pump(tracker)

                tlx = _nasa_tlx(win, sw, sh, cv2)
                end_t = eye_frames[-1].t if eye_frames else block_t0 + dur
                labels.add_task(end_t, name, phase="end")
                if tlx:
                    from fusion.labels import LabelRecord

                    labels.add(
                        LabelRecord(t=end_t, kind="nasa_tlx", value=tlx["raw_tlx"], detail=tlx)
                    )
                task_results["blocks"].append(
                    {
                        "name": name,
                        "t_start": block_t0,
                        "t_end": end_t,
                        "duration_s": end_t - block_t0,
                        "stats": {
                            k: (v if not isinstance(v, list) else [float(x) for x in v])
                            for k, v in stats.items()
                        },
                        "nasa_tlx": tlx,
                    }
                )
    finally:
        stream.stop()
        hub.stop()
        cv2.destroyAllWindows()

    # Persist
    write_frames_csv(session_dir / "eye_frames.csv", eye_frames)
    if eye_frames:
        report = artifact_intervals(
            eye_frames, compute_motion(eye_frames, fusion_cfg), config=fusion_cfg
        )
        write_mask_csv(session_dir / "mask.csv", report)
    if hr_rows:
        write_hr_windows_csv(session_dir / "hr_windows.csv", hr_rows)
    if window_rows:
        import csv

        cols = sorted({k for r in window_rows for k in r.keys()})
        cols = ["t"] + [c for c in cols if c != "t"]
        with (session_dir / "windows.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in window_rows:
                w.writerow({k: r.get(k, "") for k in cols})
    (session_dir / "task_results.json").write_text(json.dumps(task_results, indent=2))
    baseline.save()
    meta = {
        "subject_id": args.subject,
        "schema": "fusion_task_v0_f3",
        "blocks": blocks,
        "fusion_config": fusion_cfg.to_dict(),
        "disclaimer": "research prototype, not a medical device",
    }
    (session_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {session_dir / 'task_results.json'}")
    print("Done.")
    return 0


def _run_nback_with_pump(win, sw, sh, duration_s, n, isi, cv2, pump_fn) -> dict:
    letters = list(string.ascii_uppercase)
    history: list[str] = []
    correct = 0
    trials = 0
    rts: list[float] = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < duration_s:
        letter = random.choice(letters)
        target = n == 0 and letter == "X" if n == 0 else (len(history) >= n and history[-n] == letter)
        # 0-back: design says press on X
        if n == 0:
            target = letter == "X"
        stim_t = time.monotonic()
        responded = False
        hit = False
        while time.monotonic() - stim_t < isi:
            pump_fn()
            rem = duration_s - (time.monotonic() - t0)
            label = "0-back (SPACE on X)" if n == 0 else f"{n}-back (SPACE=match)"
            img = _canvas(sw, sh, letter, f"{label}  rem {rem:.0f}s")
            cv2.imshow(win, img)
            key = cv2.waitKey(16) & 0xFF
            if key == 27:
                return {"n_trials": trials, "correct": correct, "rt_ms": rts, "n": n}
            if key == ord(" ") and not responded:
                responded = True
                rts.append((time.monotonic() - stim_t) * 1000.0)
                hit = target
        trials += 1
        if target and hit:
            correct += 1
        elif (not target) and (not responded):
            correct += 1
        history.append(letter)
    return {
        "n_trials": trials,
        "correct": correct,
        "rt_ms": rts,
        "n": n,
        "accuracy": correct / max(trials, 1),
    }


def _run_arith_with_pump(win, sw, sh, duration_s, cv2, pump_fn) -> dict:
    value = 1000
    correct = 0
    trials = 0
    rts: list[float] = []
    buf = ""
    t0 = time.monotonic()
    expect = value - 7
    prompt_t = time.monotonic()
    while time.monotonic() - t0 < duration_s:
        pump_fn()
        rem = duration_s - (time.monotonic() - t0)
        img = _canvas(sw, sh, f"{value} - 7 = {buf}", f"rem {rem:.0f}s  Enter submit")
        cv2.imshow(win, img)
        key = cv2.waitKey(16) & 0xFF
        if key == 27:
            break
        if key in (8, 127):
            buf = buf[:-1]
        elif ord("0") <= key <= ord("9") or key == ord("-"):
            buf += chr(key)
        elif key in (13, 10) and buf:
            trials += 1
            rts.append((time.monotonic() - prompt_t) * 1000.0)
            try:
                if int(buf) == expect:
                    correct += 1
                    value = expect
                    expect = value - 7
            except ValueError:
                pass
            buf = ""
            prompt_t = time.monotonic()
    return {
        "n_trials": trials,
        "correct": correct,
        "rt_ms": rts,
        "final_value": value,
        "accuracy": correct / max(trials, 1),
    }


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(130)
