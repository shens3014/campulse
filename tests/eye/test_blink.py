"""Synthetic EAR-driven blink detector tests."""

from __future__ import annotations

import numpy as np

from eye.blink import BlinkDetector, ear_from_points
from eye.config import EyeConfig


def _ear_sequence_to_points(ear: float) -> np.ndarray:
    """Build fake landmark array where mean_ear ≈ ear for right eye only."""
    pts = np.zeros((478, 3), dtype=float)
    # EAR_R = (33, 160, 158, 133, 153, 144) → p1,p2,p3,p4,p5,p6
    # Place p1 at (0,0), p4 at (2,0) → horizontal = 2
    # |p2-p6|+|p3-p5| = ear * 2 * 2 = 4*ear
    pts[33, :2] = (0, 0)
    pts[133, :2] = (2, 0)
    half = 2.0 * ear  # each vertical pair contributes half
    pts[160, :2] = (0.5, half / 2)
    pts[144, :2] = (0.5, -half / 2)
    pts[158, :2] = (1.5, half / 2)
    pts[153, :2] = (1.5, -half / 2)
    # Mirror left eye similarly so mean matches
    pts[362, :2] = (10, 0)
    pts[263, :2] = (12, 0)
    pts[385, :2] = (10.5, half / 2)
    pts[380, :2] = (10.5, -half / 2)
    pts[387, :2] = (11.5, half / 2)
    pts[373, :2] = (11.5, -half / 2)
    return pts


def test_ear_formula():
    pts = _ear_sequence_to_points(0.3)
    from eye.landmarks import EAR_R

    e = ear_from_points(pts, EAR_R)
    assert abs(e - 0.3) < 1e-6


def test_standard_blink_counted():
    cfg = EyeConfig(warmup_s=0, ear_open_window_s=5, closing_confirm_frames=2)
    det = BlinkDetector(cfg)
    fps = 30
    # Warm open
    for i in range(60):
        det.update(t=i / fps, ear=0.30, pitch=0.0, iris_rel_y=0.0, valid=True)
    # Blink: drop for ~150ms then recover
    t0 = 60 / fps
    for i in range(5):
        det.update(t=t0 + i / fps, ear=0.08, pitch=0.0, iris_rel_y=0.0, valid=True)
    completed = False
    for i in range(5, 12):
        st = det.update(t=t0 + i / fps, ear=0.30, pitch=0.0, iris_rel_y=0.0, valid=True)
        completed = completed or st.blink_completed
    assert completed
    assert det.blink_count >= 1


def test_too_short_discarded():
    cfg = EyeConfig(min_blink_s=0.05, closing_confirm_frames=1)
    det = BlinkDetector(cfg)
    fps = 30
    for i in range(40):
        det.update(t=i / fps, ear=0.30, valid=True)
    t0 = 40 / fps
    det.update(t=t0, ear=0.05, valid=True)
    det.update(t=t0 + 1 / fps, ear=0.30, valid=True)  # ~33ms — too short if confirm=1 and reopen
    # Force quick open after 1 frame closed
    st = det.update(t=t0 + 2 / fps, ear=0.30, valid=True)
    assert det.blink_count == 0 or st.last_blink_duration_s is None or det.blink_count == 0


def test_long_closure_not_counted_as_blink():
    cfg = EyeConfig(max_blink_s=0.5, closing_confirm_frames=2)
    det = BlinkDetector(cfg)
    fps = 30
    for i in range(40):
        det.update(t=i / fps, ear=0.30, valid=True)
    t0 = 40 / fps
    for i in range(int(0.7 * fps)):
        det.update(t=t0 + i / fps, ear=0.05, valid=True)
    for i in range(10):
        det.update(t=t0 + 0.7 + i / fps, ear=0.30, valid=True)
    assert det.blink_count == 0
    assert det.long_closure_count >= 1


def test_slow_drop_not_blink():
    """Gradual EAR decline (looking down) should not trigger blink."""
    cfg = EyeConfig(blink_drop_speed_min=2.0, closing_confirm_frames=2)
    det = BlinkDetector(cfg)
    fps = 30
    # Slowly decrease over 2 seconds
    for i in range(60):
        ear = 0.30 - 0.20 * (i / 60.0)
        det.update(t=i / fps, ear=ear, pitch=15.0, iris_rel_y=0.3, valid=True)
    assert det.blink_count == 0
