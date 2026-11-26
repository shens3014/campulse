#!/usr/bin/env python3
"""Screen gaze calibration with F0 improvements C1–C5 + canthal_px_ref.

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
    p = argparse.ArgumentParser(description="Calibrate screen gaze mapping.")
    p.add_argument("--subject", default="self")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--distance-cm", type=float, default=55.0)
    p.add_argument("--screen-w", type=int, default=None)
    p.add_argument("--screen-h", type=int, default=None)
    p.add_argument(
        "--grid",
        type=int,
        default=None,
        metavar="N",
        help="NxN train grid (default: config calib_grid_n, usually 3 = 9-point).",
    )
    p.add_argument("--config", type=Path, default=None)
    return p.parse_args()


def grid_targets(n: int = 3, margin: float = 0.1) -> list[tuple[float, float]]:
    """C4: n×n train grid (default 3×3 = 9-point)."""
    if n < 2:
        n = 2
    xs = np.linspace(margin, 1.0 - margin, n)
    ys = np.linspace(margin, 1.0 - margin, n)
    return [(float(x), float(y)) for y in ys for x in xs]


def validation_targets() -> list[tuple[float, float]]:
    return [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]


def _reject_outliers(frames: list[dict], n_mad: float) -> list[dict]:
    """C2: drop frames whose feature vector is > n_mad from median."""
    from eye.calibration import mad_mask

    if len(frames) < 5:
        return frames
    X = np.asarray([f["feats"] for f in frames], dtype=float)
    keep = mad_mask(X, n_mad=n_mad)
    return [f for f, k in zip(frames, keep) if k]


def _head_std_ok(frames: list[dict], thr_deg: float) -> bool:
    """C1: yaw/pitch std within a point must stay below threshold."""
    if len(frames) < 3:
        return False
    yaw = np.array([f["yaw"] for f in frames], dtype=float)
    pitch = np.array([f["pitch"] for f in frames], dtype=float)
    return float(np.std(yaw)) <= thr_deg and float(np.std(pitch)) <= thr_deg


def _sample_point(
    *,
    cap,
    landmarker,
    quality,
    cfg,
    win: str,
    sw: int,
    sh: int,
    t0: float,
    kind: str,
    pid: int,
    nx: float,
    ny: float,
    cv2,
) -> list[dict]:
    from eye.blink import mean_ear
    from eye.calibration import build_feature_row
    from eye.gaze import iris_rel_each
    from eye.head_pose import estimate_head_pose
    from eye.landmarks import canthal_distance_px

    while True:
        collected: list[dict] = []
        start = time.monotonic()
        while time.monotonic() - start < cfg.calib_point_display_s:
            ok, bgr = cap.read()
            now = time.monotonic()
            elapsed = now - start
            canvas = np.zeros((sh, sw, 3), dtype=np.uint8)
            cx, cy = int(nx * sw), int(ny * sh)
            rem = cfg.calib_point_display_s - elapsed
            rad = 18 + int(12 * (rem / cfg.calib_point_display_s))
            cv2.circle(canvas, (cx, cy), rad, (0, 220, 255), 2)
            cv2.circle(canvas, (cx, cy), 4, (0, 220, 255), -1)
            label = "validation" if kind == "val" else "calibrate"
            cv2.putText(
                canvas,
                f"{label}  look at the dot  (hold head still)",
                (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (200, 200, 200),
                2,
            )
            cv2.imshow(win, canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt

            if not ok:
                continue
            if elapsed < cfg.calib_settle_s:
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t_ms = int((now - t0) * 1000)
            lm = landmarker.process(rgb, t_ms)
            pose = estimate_head_pose(lm, cfg)
            q = quality.evaluate(rgb, lm, pose)
            ear = mean_ear(lm.points) if lm.face_present else None
            iris_l, iris_r = iris_rel_each(lm.points) if lm.face_present else (None, None)
            closed = ear is not None and ear < 0.15
            if not q.valid or (iris_l is None and iris_r is None) or not pose.ok or closed:
                continue
            feats = build_feature_row(iris_l, iris_r, float(pose.yaw), float(pose.pitch))
            canthal = canthal_distance_px(lm.points)
            collected.append(
                {
                    "t": now - t0,
                    "point_id": int(pid),
                    "kind": kind,
                    "target": [nx, ny],
                    "iris_l": None if iris_l is None else [float(iris_l[0]), float(iris_l[1])],
                    "iris_r": None if iris_r is None else [float(iris_r[0]), float(iris_r[1])],
                    "yaw": float(pose.yaw),
                    "pitch": float(pose.pitch),
                    "feats": feats.tolist(),
                    "canthal_px": None if canthal is None else float(canthal),
                }
            )

        # C2 outlier reject then C1 head-motion check
        filtered = _reject_outliers(collected, cfg.calib_outlier_mad)
        if len(filtered) < cfg.calib_min_frames_per_point:
            print(
                f"Point {pid}: only {len(filtered)} frames after outlier reject "
                f"(raw {len(collected)}) — retry"
            )
            continue
        if not _head_std_ok(filtered, cfg.calib_head_std_deg):
            print(f"Point {pid}: head moved (yaw/pitch std > {cfg.calib_head_std_deg}°) — retry")
            # Show brief warning
            warn = np.zeros((sh, sw, 3), dtype=np.uint8)
            cv2.putText(
                warn,
                "Please keep your head still — remasuring",
                (40, sh // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 180, 255),
                2,
            )
            cv2.imshow(win, warn)
            cv2.waitKey(800)
            continue
        print(f"Point {pid} ({kind}): {len(filtered)} frames")
        return filtered


def main() -> int:
    args = parse_args()
    import cv2

    from eye.calibration import GazeModel
    from eye.config import EyeConfig
    from eye.landmarks import FaceLandmarker
    from eye.paths import gaze_model_path, landmarker_model_path, new_calib_dir
    from eye.quality import QualityGate

    cfg = EyeConfig.load(args.config) if args.config else EyeConfig()
    if args.grid is not None:
        cfg.calib_grid_n = max(2, int(args.grid))
    if not landmarker_model_path().is_file():
        print(f"Missing landmarker model: {landmarker_model_path()}", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Cannot open camera {args.camera}", file=sys.stderr)
        return 1

    win = "gaze_calib"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    cv2.imshow(win, blank)
    cv2.waitKey(50)
    sw = args.screen_w or 1920
    sh = args.screen_h or 1080
    try:
        rect = cv2.getWindowImageRect(win)
        if rect[2] > 100 and rect[3] > 100:
            sw, sh = int(rect[2]), int(rect[3])
    except Exception:
        pass
    if args.screen_w:
        sw = args.screen_w
    if args.screen_h:
        sh = args.screen_h
    n_grid = cfg.calib_grid_n
    grid_label = f"{n_grid}x{n_grid}"
    if n_grid == 3:
        grid_label += " (9-point train grid)"
    print(
        f"Screen assumed {sw}x{sh}, distance {args.distance_cm} cm, "
        f"grid {grid_label}"
    )

    train_pts = grid_targets(n_grid, cfg.calib_margin)
    val_pts = validation_targets()
    # point_id: train 0..N-1, val 100..103
    train_seq = [("train", i, pt) for i, pt in enumerate(train_pts)]
    val_seq = [("val", 100 + i, pt) for i, pt in enumerate(val_pts)]
    sequence = train_seq + val_seq
    random.shuffle(sequence)

    samples: list[dict] = []
    quality = QualityGate(cfg)
    t0 = time.monotonic()

    try:
        with FaceLandmarker(cfg) as landmarker:
            pending = list(sequence)
            while pending:
                kind, pid, (nx, ny) = pending.pop(0)
                frames = _sample_point(
                    cap=cap,
                    landmarker=landmarker,
                    quality=quality,
                    cfg=cfg,
                    win=win,
                    sw=sw,
                    sh=sh,
                    t0=t0,
                    kind=kind,
                    pid=pid,
                    nx=nx,
                    ny=ny,
                    cv2=cv2,
                )
                samples.extend(frames)

            # Fit once, then C5: remasure bad validation points individually
            def _fit(all_samples: list[dict]):
                X = np.asarray([s["feats"] for s in all_samples], dtype=float)
                y = np.asarray([s["target"] for s in all_samples], dtype=float)
                pids = np.asarray([s["point_id"] for s in all_samples], dtype=int)
                val_mask = np.asarray([s["kind"] == "val" for s in all_samples], dtype=bool)
                model = GazeModel(
                    args.subject,
                    screen_px=(sw, sh),
                    distance_cm=args.distance_cm,
                )
                report = model.fit(
                    X,
                    y,
                    point_ids=pids,
                    val_mask=val_mask,
                    alphas=cfg.calib_alphas,
                    accept_err_deg=cfg.calib_accept_err_deg,
                )
                return model, report

            model, report = _fit(samples)
            for pid, err in sorted(report.val_err_by_point.items()):
                print(f"  val point {pid}: {err:.2f}°")

            # C5 remasure loop (at most one retry per val point)
            bad = [
                pid
                for pid, err in report.val_err_by_point.items()
                if np.isfinite(err) and err > cfg.calib_point_retry_err_deg
            ]
            if bad:
                print(
                    f"Remasuring {len(bad)} validation point(s) with error > "
                    f"{cfg.calib_point_retry_err_deg}°"
                )
                # Drop old frames for those points
                samples = [s for s in samples if not (s["kind"] == "val" and s["point_id"] in bad)]
                for pid in bad:
                    idx = pid - 100
                    if 0 <= idx < len(val_pts):
                        nx, ny = val_pts[idx]
                        frames = _sample_point(
                            cap=cap,
                            landmarker=landmarker,
                            quality=quality,
                            cfg=cfg,
                            win=win,
                            sw=sw,
                            sh=sh,
                            t0=t0,
                            kind="val",
                            pid=pid,
                            nx=nx,
                            ny=ny,
                            cv2=cv2,
                        )
                        samples.extend(frames)
                model, report = _fit(samples)
                for pid, err in sorted(report.val_err_by_point.items()):
                    print(f"  val point {pid}: {err:.2f}°")

    except KeyboardInterrupt:
        cap.release()
        cv2.destroyAllWindows()
        print("Cancelled.")
        return 1

    cap.release()
    cv2.destroyAllWindows()

    if not samples:
        print("No samples collected.", file=sys.stderr)
        return 1

    canthals = [s["canthal_px"] for s in samples if s.get("canthal_px")]
    canthal_ref = float(np.median(canthals)) if canthals else None
    model.canthal_px_ref = canthal_ref

    cm_per_deg = args.distance_cm * np.tan(np.deg2rad(1.0))
    print(
        f"train_err={report.train_err_deg:.2f}° (~{report.train_err_deg * cm_per_deg:.1f} cm)  "
        f"val_err={report.val_err_deg:.2f}° (~{report.val_err_deg * cm_per_deg:.1f} cm)  "
        f"alpha={report.alpha}  canthal_px_ref={canthal_ref}"
    )

    # Strip heavy feats from saved samples (keep iris for debug)
    slim = []
    for s in samples:
        slim.append({k: v for k, v in s.items() if k != "feats"})

    calib_dir = new_calib_dir(args.subject)
    (calib_dir / "samples.json").write_text(json.dumps({"samples": slim}, indent=2))
    (calib_dir / "meta.json").write_text(
        json.dumps(
            {
                "subject_id": args.subject,
                "screen_px": [sw, sh],
                "distance_cm": args.distance_cm,
                "config": cfg.to_dict(),
                "canthal_px_ref": canthal_ref,
                "report": {
                    "alpha": report.alpha,
                    "train_err_deg": report.train_err_deg,
                    "val_err_deg": report.val_err_deg,
                    "n_train": report.n_train,
                    "n_val": report.n_val,
                    "accepted": report.accepted,
                    "val_err_by_point": {str(k): v for k, v in report.val_err_by_point.items()},
                },
            },
            indent=2,
        )
    )
    print(f"Saved samples: {calib_dir}")

    if not report.accepted:
        print(
            f"Validation error {report.val_err_deg:.2f}° exceeds "
            f"{cfg.calib_accept_err_deg}° — model NOT saved. Recalibrate.",
            file=sys.stderr,
        )
        return 2

    out = gaze_model_path(args.subject)
    model.save(out)
    print(f"Saved gaze model: {out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(130)
