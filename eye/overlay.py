"""OpenCV overlay helpers for realtime / calibration UIs."""

from __future__ import annotations

import cv2
import numpy as np

from eye.landmarks import EYE_OVAL_L, EYE_OVAL_R, IRIS_CENTER_L, IRIS_CENTER_R
from eye.types import FrameEyeState


def draw_frame_overlay(
    frame_bgr: np.ndarray,
    state: FrameEyeState,
    *,
    warmup: bool = False,
    experimental: bool = False,
    pose_drift: bool = False,
) -> np.ndarray:
    out = frame_bgr
    lm = getattr(state, "_landmarks", None)
    if lm is not None and lm.face_present and lm.points.shape[0] > 0:
        pts = lm.points
        for oval in (EYE_OVAL_R, EYE_OVAL_L):
            poly = pts[list(oval), :2].astype(np.int32)
            cv2.polylines(out, [poly], isClosed=True, color=(80, 200, 80), thickness=1)
        for idx in (IRIS_CENTER_R, IRIS_CENTER_L):
            c = tuple(pts[idx, :2].astype(int))
            cv2.circle(out, c, 2, (0, 220, 255), -1)

    y = 24
    font = cv2.FONT_HERSHEY_SIMPLEX

    def put(text: str, color=(220, 220, 220)) -> None:
        nonlocal y
        cv2.putText(out, text, (12, y), font, 0.55, color, 1, cv2.LINE_AA)
        y += 22

    if warmup:
        put("warming up", (0, 200, 255))
    if not state.quality.valid or state.quality.score < 0.5:
        put(f"low quality ({state.quality.score:.2f})", (0, 0, 255))
        if state.quality.reasons:
            put(";".join(state.quality.reasons), (0, 80, 255))
    else:
        put(f"quality {state.quality.score:.2f}")

    put(f"dir {state.gaze.direction}  openness {state.blink.openness or 0:.2f}")
    put(
        f"blinks {state.blink.blink_rate_per_min or 0:.1f}/min  "
        f"PERCLOS {state.blink.perclos or 0:.2f}  phase {state.blink.phase}"
    )
    if state.gaze.screen_xy is not None:
        sx, sy = state.gaze.screen_xy
        put(f"screen ({sx:.2f}, {sy:.2f})")
        h, w = out.shape[:2]
        cv2.circle(out, (int(sx * w), int(sy * h)), 8, (0, 140, 255), 2)
    if pose_drift:
        put("pose changed — recalibrate", (0, 140, 255))
    if experimental:
        put(
            f"pupil L/R {state.pupil.ratio_l} / {state.pupil.ratio_r}  "
            f"event {state.event.label}"
        )

    # Openness bar
    bar_x, bar_y, bar_w, bar_h = 12, out.shape[0] - 28, 120, 12
    cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), 1)
    o = 0.0 if state.blink.openness is None else float(state.blink.openness)
    cv2.rectangle(
        out,
        (bar_x, bar_y),
        (bar_x + int(bar_w * o), bar_y + bar_h),
        (80, 200, 80),
        -1,
    )
    return out
