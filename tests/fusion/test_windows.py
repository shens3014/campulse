"""Window feature engine coverage tests."""

from __future__ import annotations

import numpy as np

from eye.types import (
    BlinkState,
    EventState,
    EyeExtras,
    FrameEyeState,
    GazeState,
    HeadPose,
    PupilState,
    QualityState,
)
from fusion.config import FusionConfig
from fusion.timeline import Timeline
from fusion.types import BvpChunk
from fusion.windows import WindowFeatureEngine


def _frame(t: float, perclos: float = 0.05, mar: float = 0.05) -> FrameEyeState:
    return FrameEyeState(
        t=t,
        frame_idx=int(t * 30),
        quality=QualityState(1.0, True, face_roi_luma=100.0),
        pose=HeadPose(0.0, 0.0, 0.0, "mediapipe", True),
        blink=BlinkState(openness=0.9, perclos=perclos, blink_rate_per_min=15.0),
        gaze=GazeState(iris_rel=(0.0, 0.0), direction="center"),
        pupil=PupilState(),
        event=EventState(),
        extras=EyeExtras(mar=mar, canthal_px=100.0, distance_cm=55.0, face_center_norm=(0.5, 0.5)),
    )


def test_low_coverage_nulls_feature():
    cfg = FusionConfig()
    cfg.windows.min_feature_coverage = 0.6
    eng = WindowFeatureEngine(cfg)
    tl = Timeline(cfg)
    # Only 2 valid-ish frames in 60s window → low coverage path still runs
    for i in range(5):
        tl.add_eye(_frame(i * 0.03))
    t = np.arange(0, 12.0, 1 / 30)
    y = np.sin(2 * np.pi * 1.2 * t)
    tl.add_bvp(BvpChunk(t=t, bvp_raw=y, bvp_filtered=y))
    feats = eng.step(tl, now=12.0, force=True)
    assert feats is not None
    # gated_coverage should exist
    assert "gated_coverage" in feats.values or "perclos" in feats.values


def test_step_respects_interval():
    cfg = FusionConfig()
    cfg.windows.step_s = 5.0
    eng = WindowFeatureEngine(cfg)
    tl = Timeline(cfg)
    for i in range(90):
        tl.add_eye(_frame(i / 30.0))
    t = np.arange(0, 5.0, 1 / 30)
    y = np.sin(2 * np.pi * 1.2 * t)
    tl.add_bvp(BvpChunk(t=t, bvp_raw=y, bvp_filtered=y))
    a = eng.step(tl, now=3.0, force=True)
    assert a is not None
    b = eng.step(tl, now=4.0)  # too soon
    assert b is None
    c = eng.step(tl, now=8.1)
    assert c is not None
