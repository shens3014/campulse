#!/usr/bin/env python3
"""Simplified stress protocol: rest, timed subtraction, optional speech prep.

Research prototype only — not a medical device, not an anxiety assessment.
Block order is the order you pass. Wrong answers reset the subtraction;
the on-screen line is “不对，从头再来”, never an insult.
Press s to skip the current block, q to end the session.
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


class _Quit(Exception):
    pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Personal stress-protocol session.")
    p.add_argument("--subject", default="self")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--fusion-config", type=Path, default=None)
    p.add_argument("--blocks", default="rest,arith_stress,rest")
    p.add_argument("--block-s", type=float, default=180.0)
    p.add_argument("--speech-s", type=float, default=120.0)
    p.add_argument("--with-pss", action="store_true")
    p.add_argument("--experimental", action="store_true")
    return p.parse_args()


def _screen(sw: int, sh: int, title: str, sub: str, bar: float | None = None) -> np.ndarray:
    import cv2

    from apps.ui.text import draw_text

    img = np.full((sh, sw, 3), 128, dtype=np.uint8)
    draw_text(img, title, (80, sh // 2 - 60), font_size=54, color=(40, 40, 40))
    draw_text(img, sub, (48, sh - 90), font_size=28, color=(50, 50, 50))
    if bar is not None:
        width = int(max(0.0, min(1.0, bar)) * (sw - 96))
        cv2.rectangle(img, (48, sh // 2 + 20), (48 + width, sh // 2 + 48), (60, 60, 60), -1)
    return img


def _pump_key(win, image, cv2) -> str:
    cv2.imshow(win, image)
    key = cv2.waitKey(16) & 0xFF
    if key == ord("q"):
        raise _Quit()
    if key == ord("s"):
        return "skip"
    return chr(key) if 32 <= key < 127 else ""


def _run_timed(win, sw, sh, duration_s, title, pump, cv2) -> dict:
    t0 = time.monotonic()
    while time.monotonic() - t0 < duration_s:
        pump()
        rem = duration_s - (time.monotonic() - t0)
        img = _screen(sw, sh, title, f"剩余 {rem:.0f} 秒    s 跳过这段    q 结束")
        if _pump_key(win, img, cv2) == "skip":
            return {"skipped": True}
    return {"skipped": False}


def _run_arith(win, sw, sh, duration_s, pump, cv2) -> dict:
    from fusion.stress_tasks import ArithStress

    task = ArithStress()
    t0 = time.monotonic()
    trial_t = t0
    flash = ""
    flash_until = 0.0
    while time.monotonic() - t0 < duration_s:
        pump()
        now = time.monotonic()
        if flash and now >= flash_until:
            flash = ""
        if not flash and now - trial_t >= task.trial_s:
            task.timeout()
            flash = "时间到，从头再来"
            flash_until = now + 0.6
            trial_t = now
        rem = duration_s - (now - t0)
        trial_frac = max(0.0, 1.0 - (now - trial_t) / task.trial_s)
        title = f"{task.value} − 13 = {task.buf}"
        sub = flash or f"剩余 {rem:.0f} 秒    输入后回车    s 跳过    q 结束"
        img = _screen(sw, sh, title, sub, bar=trial_frac)
        cv2.imshow(win, img)
        key = cv2.waitKey(16) & 0xFF
        if key == ord("q"):
            raise _Quit()
        if key == ord("s"):
            stats = task.stats()
            stats["skipped"] = True
            return stats
        if key in (8, 127):
            task.buf = task.buf[:-1]
        elif ord("0") <= key <= ord("9") or (key == ord("-") and not task.buf):
            task.buf += chr(key)
        elif key in (13, 10) and task.buf:
            result = task.submit(task.buf)
            if result == "again":
                flash = "不对，从头再来"
                flash_until = time.monotonic() + 0.6
            trial_t = time.monotonic()
    stats = task.stats()
    stats["skipped"] = False
    return stats


def _ask_sam(win, sw, sh, pump, cv2) -> int | None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30:
        pump()
        img = _screen(sw, sh, "刚才有多紧张？ 1–9", "1 几乎没有    9 非常紧张    0 跳过")
        cv2.imshow(win, img)
        key = cv2.waitKey(16) & 0xFF
        if key == ord("q"):
            raise _Quit()
        if key == ord("0") or key == ord("s"):
            return None
        if ord("1") <= key <= ord("9"):
            return key - ord("0")
    return None


def _ask_pss(win, sw, sh, pump, cv2) -> list[int] | None:
    from fusion.stress_tasks import PSS10_PROMPTS

    answers: list[int] = []
    for prompt in PSS10_PROMPTS:
        while True:
            pump()
            img = _screen(sw, sh, prompt, f"第 {len(answers) + 1}/10 题    按 0–4    Esc 跳过整份")
            cv2.imshow(win, img)
            key = cv2.waitKey(16) & 0xFF
            if key == 27 or key == ord("q"):
                if key == ord("q"):
                    raise _Quit()
                return None
            if ord("0") <= key <= ord("4"):
                answers.append(key - ord("0"))
                break
    return answers


def main() -> int:
    args = parse_args()
    from fusion.stress_tasks import block_duration, parse_blocks, score_pss10, speech_phase_split, time_in_level

    try:
        blocks = parse_blocks(args.blocks)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    import cv2

    from eye.config import EyeConfig
    from eye.paths import landmarker_model_path
    from eye.summary import write_frames_csv
    from eye.tracker import EyeTracker
    from fusion.artifacts import artifact_intervals, write_mask_csv
    from fusion.baseline import PersonalBaseline
    from fusion.capture import CaptureHub
    from fusion.config import FusionConfig
    from fusion.labels import LabelStore
    from fusion.motion import compute_motion
    from fusion.paths import new_session_dir
    from fusion.rppg_stream import RppgStream
    from fusion.states.fatigue import FatigueModel
    from fusion.states.load import LoadModel
    from fusion.states.recovery import RecoveryPoint, RecoveryTracker
    from fusion.states.stress import StressContext, StressModel
    from fusion.timeline import Timeline
    from fusion.types import TimelineEvent
    from fusion.windows import WindowFeatureEngine

    if not landmarker_model_path().is_file():
        print(f"缺少面部模型：{landmarker_model_path()}", file=sys.stderr)
        return 1

    eye_cfg = EyeConfig()
    eye_cfg.experimental = bool(args.experimental)
    fusion_cfg = FusionConfig.load(args.fusion_config) if args.fusion_config else FusionConfig()
    print("研究原型，不是医疗器械，不能用来判断焦虑或抑郁。")
    print("分段顺序保持不变。答错会从头再减，屏幕上只写“不对，从头再来”。")
    print(f"分段: {blocks}")

    hub = CaptureHub(args.camera, fusion_cfg)
    stream = RppgStream(config=fusion_cfg)
    stream.attach_queue(hub.subscribe_all_frames())
    timeline = Timeline(fusion_cfg)
    win_engine = WindowFeatureEngine(fusion_cfg)
    baseline = PersonalBaseline.load(args.subject, config=fusion_cfg)
    fatigue_model = FatigueModel(fusion_cfg)
    load_model = LoadModel(fusion_cfg)
    stress_model = StressModel(fusion_cfg)
    recovery = RecoveryTracker(fusion_cfg.recovery)
    labels = LabelStore()
    eye_frames = []
    window_rows = []
    current_block = None
    results = {"blocks": [], "order": blocks, "sam_stress": [], "pss": None}

    def pump(tracker: EyeTracker) -> None:
        for _ in range(3):
            item = hub.latest_for_eye()
            if item is None:
                break
            rgb, t_abs = item
            state = tracker.process(rgb, t_abs)
            timeline.add_eye(state, state.extras)
            eye_frames.append(state)
            chunk = stream.pull_bvp()
            if chunk is not None:
                timeline.add_bvp(chunk)
            te = timeline.rel(t_abs)
            feats = win_engine.step(timeline, te)
            if feats is None:
                continue
            baseline.observe(feats, rest=current_block == "rest")
            fat = fatigue_model.estimate(feats, baseline)
            load = load_model.estimate(feats, baseline, face_present=state.quality.valid)
            sctx = StressContext(
                face_present=state.quality.valid,
                task_segment=current_block,
                fatigue_level=fat.level,
                load_label=load.label,
                engagement_z=load.engagement_z,
                load_z=load.load_z,
                affect_enabled=False,
            )
            stress = stress_model.estimate(feats, baseline, context=sctx)
            row = feats.to_flat()
            row["fatigue_level"] = fat.level
            row["load_label"] = load.label
            row["stress_z"] = stress.value
            row["stress_level"] = stress.level
            row["stress_conf"] = stress.confidence
            row["stress_top3"] = json.dumps([[n, c] for n, c in stress.contributors[:3]])
            row["stress_model"] = stress.model
            row["task_block"] = current_block
            recovery.add(
                RecoveryPoint(
                    t=float(feats.t),
                    hr=feats.get("hr_gated"),
                    rmssd=feats.get("rmssd"),
                    hr_cov=feats.coverage("hr_gated"),
                    rmssd_cov=feats.coverage("rmssd"),
                    speech_ratio=feats.get("speech_ratio"),
                )
            )
            published = recovery.publish_fields()
            if published:
                row.update(published)
            window_rows.append(row)

    session_dir = None
    win = "stress_protocol"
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
            print("没有摄像头画面。", file=sys.stderr)
            return 1
        session_dir = new_session_dir(args.subject, "stress")
        labels.attach(session_dir / "labels.jsonl")
        stream.start(session_t0=timeline.t0)
        baseline.start_session(0.0)
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        sw, sh = 1280, 720
        try:
            rect = cv2.getWindowImageRect(win)
            if rect[2] > 100 and rect[3] > 100:
                sw, sh = int(rect[2]), int(rect[3])
        except Exception:
            pass

        with EyeTracker(
            eye_cfg, subject_id=args.subject, source=f"camera:{args.camera}"
        ) as tracker:
            for name in blocks:
                current_block = name
                for _ in range(5):
                    pump(tracker)
                block_t0 = eye_frames[-1].t if eye_frames else 0.0
                labels.add_task(block_t0, name, phase="start")
                timeline.add_event(
                    TimelineEvent(t=block_t0, kind="task", payload={"value": name, "phase": "start"})
                )
                dur = block_duration(name, args.block_s, args.speech_s)
                print(f"=== {name} {dur:.0f}s ===")
                if name == "rest":
                    stats = _run_timed(win, sw, sh, dur, "安静坐着，看屏幕中央", lambda: pump(tracker), cv2)
                elif name == "prep":
                    stats = _run_timed(
                        win,
                        sw,
                        sh,
                        dur,
                        "接下来有计时。答错会从头再来。",
                        lambda: pump(tracker),
                        cv2,
                    )
                elif name == "arith_stress":
                    stats = _run_arith(win, sw, sh, dur, lambda: pump(tracker), cv2)
                elif name == "speech_prep":
                    prep_s, speak_s = speech_phase_split(dur)
                    first = _run_timed(
                        win, sw, sh, prep_s, "看镜头，想一段一分钟的自我介绍", lambda: pump(tracker), cv2
                    )
                    second = {"skipped": True}
                    if not first.get("skipped") and speak_s > 0:
                        second = _run_timed(
                            win,
                            sw,
                            sh,
                            speak_s,
                            "请口述。本机不录音，也不上传。",
                            lambda: pump(tracker),
                            cv2,
                        )
                    stats = {"prep_skipped": first.get("skipped"), "speak_skipped": second.get("skipped")}
                else:
                    continue
                for _ in range(8):
                    pump(tracker)
                end_t = eye_frames[-1].t if eye_frames else block_t0 + dur
                labels.add_task(end_t, name, phase="end")
                if name in ("arith_stress", "speech_prep"):
                    recovery.mark(end_t, ref_end=block_t0)
                sam = _ask_sam(win, sw, sh, lambda: pump(tracker), cv2)
                if sam is not None:
                    labels.add_sam_stress(end_t, sam)
                    results["sam_stress"].append({"t": end_t, "block": name, "value": sam})
                results["blocks"].append(
                    {"name": name, "t_start": block_t0, "t_end": end_t, "stats": stats}
                )
            if args.with_pss:
                items = _ask_pss(win, sw, sh, lambda: pump(tracker), cv2)
                if items is not None:
                    total = score_pss10(items)
                    t = eye_frames[-1].t if eye_frames else 0.0
                    labels.add_pss(t, total, items=items)
                    results["pss"] = {"value": total, "items": items}
    except _Quit:
        print("会话结束。")
    finally:
        stream.stop()
        hub.stop()
        cv2.destroyAllWindows()

    if session_dir is None:
        return 1
    write_frames_csv(session_dir / "eye_frames.csv", eye_frames)
    if eye_frames:
        report = artifact_intervals(eye_frames, compute_motion(eye_frames, fusion_cfg), config=fusion_cfg)
        write_mask_csv(session_dir / "mask.csv", report)
    if window_rows:
        import csv

        cols = ["t"] + sorted({k for row in window_rows for k in row.keys() if k != "t"})
        with (session_dir / "windows.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=cols)
            writer.writeheader()
            for row in window_rows:
                writer.writerow({k: row.get(k, "") for k in cols})
    levels = [row.get("stress_level") for row in window_rows]
    summary = {
        "schema": "stress_protocol_v1",
        "subject_id": args.subject,
        "blocks": blocks,
        "states": {
            "stress": {
                "model": "rule_v1",
                "time_in_level": time_in_level(levels),
                "calibrated_personal": False,
            }
        },
        "disclaimer": "research prototype, not a medical device; not an anxiety or depression assessment",
    }
    (session_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (session_dir / "protocol_results.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )
    (session_dir / "meta.json").write_text(
        json.dumps({"subject_id": args.subject, "blocks": blocks, "schema": "stress_protocol_v1"}, indent=2),
        encoding="utf-8",
    )
    try:
        baseline.save()
    except Exception as exc:
        print(f"基线未保存：{exc}", file=sys.stderr)
    print(f"写入 {session_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n中断。")
        raise SystemExit(130)
