"""OpenCV pre-recording gate. Returns ready / skipped / abort / unavailable / camera.

Call this before creating a session directory. The camera is released before return.
"""

from __future__ import annotations

import time

import numpy as np

from fusion.config import SetupConfig
from fusion.setup_check import SetupCheck, SetupObservation


def run_setup_gate(
    camera: int,
    subject: str,
    *,
    config: SetupConfig | None = None,
) -> str:
    from eye.config import EyeConfig
    from eye.paths import landmarker_model_path
    from eye.tracker import EyeTracker

    if not landmarker_model_path().is_file():
        print(f"缺少面部模型：{landmarker_model_path()}")
        print("开测检查需要它。若这次要跳过检查，请加 --skip-setup。")
        return "unavailable"

    import cv2

    from apps.ui.text import text_overlay

    cfg = config or SetupConfig()
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print(f"打不开摄像头 {camera}")
        return "camera"

    checker = SetupCheck(cfg)
    latched_at: float | None = None
    prev_pose = None
    prev_center = None
    prev_luma = None
    prev_t = None
    win = "setup_check"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    try:
        with EyeTracker(EyeConfig(), subject_id=subject, source=f"camera:{camera}") as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    continue
                now = time.monotonic()
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                state = tracker.process(rgb, now)
                reasons = state.quality.reasons or []
                omega = None
                face_speed = None
                if (
                    prev_pose is not None
                    and prev_t is not None
                    and state.pose.ok
                    and prev_pose.ok
                    and now > prev_t
                ):
                    dt = now - prev_t
                    dy = state.pose.yaw - prev_pose.yaw
                    dp = state.pose.pitch - prev_pose.pitch
                    dr = state.pose.roll - prev_pose.roll
                    omega = float(np.sqrt(dy * dy + dp * dp + dr * dr) / dt)
                center = None if state.extras is None else state.extras.face_center_norm
                if center is not None and prev_center is not None and prev_t is not None and now > prev_t:
                    d = float(np.hypot(center[0] - prev_center[0], center[1] - prev_center[1]))
                    face_speed = (d / 0.15) / (now - prev_t)
                luma = state.quality.face_roi_luma
                jump = (
                    prev_luma is not None
                    and luma is not None
                    and abs(luma - prev_luma) >= cfg.exposure_jump_gray
                )
                status = checker.update(
                    SetupObservation(
                        t=now,
                        no_face="no_face" in reasons,
                        ipd_px=None if state.extras is None else state.extras.ipd_px,
                        pose_extreme="pose_extreme" in reasons,
                        blur="blur" in reasons,
                        dark="dark" in reasons,
                        bright="bright" in reasons,
                        glare="glare" in reasons,
                        omega_deg_s=omega,
                        face_speed=face_speed,
                        exposure_jump=bool(jump),
                    )
                )
                prev_pose = state.pose
                prev_center = center
                prev_luma = luma
                prev_t = now

                vis = frame
                with text_overlay(vis) as put:
                    put("检查画面", (24, 24), font_size=36, color=(240, 240, 240))
                    put(status.message, (24, 78), font_size=32, color=(240, 240, 240))
                    put(
                        f"{min(status.elapsed_s, cfg.window_s):.1f} / {cfg.window_s:.0f} 秒",
                        (24, 124),
                        font_size=24,
                        color=(220, 220, 220),
                    )
                    put("s 跳过 · q 退出", (24, 164), font_size=22, color=(200, 200, 200))
                cv2.imshow(win, vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    return "abort"
                if key == ord("s"):
                    return "skipped"
                if status.ready and latched_at is None:
                    latched_at = now
                if latched_at is not None and now - latched_at >= cfg.ready_hold_s:
                    return "ready"
                if not status.ready:
                    latched_at = None
    finally:
        cap.release()
        cv2.destroyWindow(win)
