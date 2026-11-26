#!/usr/bin/env python3
"""Personal affect calibration: neutral face + posed AU actions (§5).

Research prototype only — not a medical device. Press q to abort.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


POSED = [
    ("posed_AU12", "轻轻微笑"),
    ("posed_AU12", "开怀大笑（露齿、眼睛眯起）"),  # also drives AU6; ranked as AU12
    ("posed_AU4", "皱眉"),
    ("posed_AU2", "抬眉"),  # AU1+AU2; we key as AU2 for outer raise check
    ("posed_AU15", "嘴角向下（难过的嘴）"),
    ("posed_AU9", "皱鼻子"),
    ("posed_AU23_24", "抿紧嘴唇"),
    ("posed_AU5", "睁大眼睛"),
    ("posed_AU25_26", "张嘴"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Calibrate personal neutral face for affect.")
    p.add_argument("--subject", default="self")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--forget", action="store_true", help="Delete subject affect data/models")
    return p.parse_args()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _show(win, sw, sh, title: str, sub: str, cv2, draw_text):
    img = np.full((sh, sw, 3), (40, 40, 40), dtype=np.uint8)
    draw_text(img, title, (40, sh // 2 - 20), font_size=36, color=(220, 220, 220))
    draw_text(img, sub, (40, sh // 2 + 40), font_size=22, color=(160, 160, 160))
    cv2.imshow(win, img)
    cv2.waitKey(1)


def main() -> int:
    args = parse_args()
    from affect.paths import forget_subject, neutral_model_path, new_calib_dir
    from affect.au_map import blendshapes_to_au, AU_NAMES
    from affect.config import AffectConfig
    from affect.neutral import NeutralModel
    from apps.ui.text import draw_text
    from eye.config import EyeConfig
    from eye.paths import landmarker_model_path
    from eye.tracker import EyeTracker

    if args.forget:
        removed = forget_subject(args.subject)
        print(f"Removed: {removed or '(nothing)'}")
        return 0

    import cv2

    if not landmarker_model_path().is_file():
        print(f"Missing landmarker: {landmarker_model_path()}", file=sys.stderr)
        return 1

    eye_cfg = EyeConfig(output_blendshapes=True)
    calib_dir = new_calib_dir(args.subject)
    print(f"Calib dir: {calib_dir}")

    win = "Affect calibrate"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    cv2.imshow(win, blank)
    cv2.waitKey(50)
    sw, sh = 1280, 720
    try:
        rect = cv2.getWindowImageRect(win)
        if rect[2] > 100 and rect[3] > 100:
            sw, sh = int(rect[2]), int(rect[3])
    except Exception:
        pass

    samples: list[dict] = []
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Cannot open camera", file=sys.stderr)
        return 1

    def collect(step: str, duration_s: float, prompt: str, *, round_id: int = 0, drop_s: float = 1.0):
        t0 = time.monotonic()
        with EyeTracker(eye_cfg, subject_id=args.subject, source=f"camera:{args.camera}") as tracker:
            while time.monotonic() - t0 < duration_s:
                ok, bgr = cap.read()
                if not ok:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                t_abs = time.monotonic()
                state = tracker.process(rgb, t_abs)
                lm = tracker.last_landmarks
                elapsed = t_abs - t0
                rem = duration_s - elapsed
                _show(win, sw, sh, prompt, f"{rem:.0f}s  (q abort)", cv2, draw_text)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    raise KeyboardInterrupt
                if elapsed < drop_s:
                    continue
                if lm is None or not lm.face_present or lm.blendshapes is None:
                    continue
                if not state.quality.valid or not state.pose.ok:
                    continue
                proxy = blendshapes_to_au(lm.blendshapes)
                if proxy is None:
                    continue
                samples.append(
                    {
                        "step": step,
                        "round": round_id,
                        "t": elapsed,
                        "au_raw": proxy.raw.tolist(),
                        "yaw": float(state.pose.yaw),
                        "pitch": float(state.pose.pitch),
                    }
                )

    try:
        # Step 1 neutral
        collect("neutral", 30.0, "中性脸：自然看中央十字", drop_s=3.0)
        # Step 2 pose
        collect("pose", 20.0, "中性脸：缓慢转头跟随（±15°）", drop_s=1.0)
        # Step 3 posed × 2 rounds shuffled
        actions = list(POSED)
        for rnd in range(2):
            order = actions.copy()
            np.random.shuffle(order)
            for step, prompt in order:
                # Map duplicate AU12 smile variants
                collect(step, 3.0, prompt, round_id=rnd, drop_s=1.0)
                collect("neutral", 3.0, "放松回中性", round_id=rnd, drop_s=0.5)
        # Step 4 retest
        collect("neutral_retest", 15.0, "中性脸复测", drop_s=2.0)
    except KeyboardInterrupt:
        print("Aborted.")
        cap.release()
        cv2.destroyAllWindows()
        return 130

    cap.release()
    cv2.destroyAllWindows()

    # Convert au_raw lists for fit
    for s in samples:
        s["au_raw"] = np.asarray(s["au_raw"], dtype=float)

    model = NeutralModel(args.subject, AffectConfig())
    mp_ver = None
    try:
        import mediapipe as mp

        mp_ver = mp.__version__
    except Exception:
        pass
    report = model.fit_from_calibration(
        samples,
        mediapipe_version=mp_ver,
        landmarker_sha256=_sha256(landmarker_model_path()),
    )
    n_pass = report["n_actions_pass"]
    n_act = report["n_actions"]
    ok = n_pass >= max(7, n_act - 2) and report["retest_ok"]
    print(f"Rank pass: {n_pass}/{n_act}  retest_ok={report['retest_ok']}")
    print(f"Unreliable: {report['unreliable']}")
    if not ok:
        print("Calibration below threshold — model saved but marked unreliable AUs.", file=sys.stderr)

    out = neutral_model_path(args.subject)
    model.save(out)
    np.savez_compressed(
        calib_dir / "samples.npz",
        steps=np.array([s["step"] for s in samples]),
        rounds=np.array([s["round"] for s in samples]),
        au_raw=np.stack([s["au_raw"] for s in samples]),
        yaw=np.array([s["yaw"] for s in samples]),
        pitch=np.array([s["pitch"] for s in samples]),
    )
    (calib_dir / "report.json").write_text(json.dumps(report, indent=2))
    (calib_dir / "meta.json").write_text(
        json.dumps(
            {
                "subject_id": args.subject,
                "model": str(out),
                "accepted": ok,
                "disclaimer": "research prototype, not a medical device",
            },
            indent=2,
        )
    )
    print(f"Saved neutral model: {out}")
    return 0 if ok else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(130)
