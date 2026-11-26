"""Artifact interval tests from synthetic eye / motion events."""

from __future__ import annotations

import numpy as np

from eye.types import (
    BlinkEvent,
    BlinkState,
    EventState,
    EyeExtras,
    FrameEyeState,
    GazeState,
    HeadPose,
    PupilState,
    QualityState,
)
from fusion.artifacts import artifact_intervals
from fusion.config import GatingConfig
from fusion.motion import compute_motion


def _frame(
    t: float,
    *,
    valid: bool = True,
    yaw: float = 0.0,
    pitch: float = 0.0,
    openness: float = 1.0,
    phase: str = "open",
    iris=(0.0, 0.0),
    mar: float = 0.05,
    luma: float = 100.0,
    face_xy=(0.5, 0.5),
    canthal: float = 100.0,
    event: str = "unknown",
) -> FrameEyeState:
    return FrameEyeState(
        t=t,
        frame_idx=int(t * 30),
        quality=QualityState(1.0 if valid else 0.2, valid, face_roi_luma=luma),
        pose=HeadPose(yaw, pitch, 0.0, "mediapipe", True),
        blink=BlinkState(openness=openness, phase=phase),  # type: ignore[arg-type]
        gaze=GazeState(iris_rel=iris, direction="center"),
        pupil=PupilState(),
        event=EventState(label=event),  # type: ignore[arg-type]
        extras=EyeExtras(
            mar=mar,
            face_roi_luma=luma,
            face_center_norm=face_xy,
            canthal_px=canthal,
        ),
    )


def test_blink_event_masks_interval():
    frames = [_frame(i / 30.0) for i in range(90)]
    ev = BlinkEvent(
        t_start=1.0,
        t_end=1.2,
        duration_s=0.2,
        min_openness=0.05,
        closing_s=0.08,
        opening_s=0.12,
        kind="blink",
    )
    cfg = GatingConfig(blink_pre_s=0.1, blink_post_s=0.2)
    report = artifact_intervals(frames, config=cfg, blink_events=[ev])
    assert report.mask.contains(1.1)
    assert report.mask.contains(0.95)  # pre
    assert report.mask.contains(1.35)  # post
    assert not report.mask.contains(0.5)
    assert "blink" in report.by_rule


def test_head_rotation_and_exposure():
    frames = []
    for i in range(60):
        t = i / 30.0
        yaw = 0.0 if i < 30 else 40.0 * (i - 30) / 30.0  # ramp → high omega
        luma = 100.0 if i != 40 else 130.0  # jump
        frames.append(_frame(t, yaw=yaw, luma=luma))
    cfg = GatingConfig(head_omega_deg_s=20.0, exposure_jump_gray=15.0)
    motion = compute_motion(frames, cfg)
    report = artifact_intervals(frames, motion, config=cfg)
    assert report.by_rule["head_rotation"]
    assert report.by_rule["exposure"]


def test_quality_invalid_run():
    frames = [_frame(i / 30.0, valid=(i < 20 or i > 40)) for i in range(60)]
    report = artifact_intervals(frames, config=GatingConfig())
    assert report.mask.coverage(20 / 30.0, 40 / 30.0) > 0.5
