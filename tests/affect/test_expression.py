"""Expression analyzer region gating tests."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from affect.config import AffectConfig
from affect.expression import ExpressionAnalyzer
from affect.neutral import NeutralModel
from eye.landmarks import BLENDSHAPE_NAMES
from eye.types import (
    BlinkState,
    EventState,
    EyeExtras,
    FrameEyeState,
    GazeState,
    HeadPose,
    LandmarkFrame,
    PupilState,
    QualityState,
)


def _eye(
    *,
    valid=True,
    yaw=0.0,
    pitch=0.0,
    mar=0.05,
    phase="open",
    ipd=80.0,
) -> FrameEyeState:
    return FrameEyeState(
        t=0.0,
        frame_idx=0,
        quality=QualityState(score=0.9 if valid else 0.2, valid=valid, reasons=[] if valid else ["dark"]),
        pose=HeadPose(yaw, pitch, 0.0, "mediapipe", True),
        blink=BlinkState(phase=phase, openness=0.9 if phase == "open" else 0.1),
        gaze=GazeState(),
        pupil=PupilState(),
        event=EventState(),
        extras=EyeExtras(mar=mar, ipd_px=ipd),
    )


def _lm(bs=None) -> LandmarkFrame:
    if bs is None:
        bs = np.zeros(len(BLENDSHAPE_NAMES))
    return LandmarkFrame(
        face_present=True,
        points=np.zeros((478, 3)),
        transform=np.eye(4),
        image_size=(1280, 720),
        blendshapes=bs,
    )


def test_speech_masks_lower_only():
    ana = ExpressionAnalyzer(AffectConfig(mar_std_th=0.01), NeutralModel("t"))
    # Feed varying MAR to trigger speech
    for i, mar in enumerate([0.05, 0.15, 0.25, 0.10, 0.20, 0.30]):
        eye = _eye(mar=mar)
        eye = replace(eye, t=float(i) * 0.1)
        # FrameEyeState is not frozen; set t directly
        eye.t = float(i) * 0.1
        au, meta = ana.analyze(_lm(), eye, eye.t)
    assert meta["speech"] is True
    assert meta["upper_ok"] is True
    assert meta["lower_ok"] is False


def test_pose_extreme_fails_all():
    ana = ExpressionAnalyzer(AffectConfig(), NeutralModel("t"))
    au, meta = ana.analyze(_lm(), _eye(yaw=35.0), 0.0)
    assert meta["upper_ok"] is False
    assert meta["lower_ok"] is False
    assert "pose_extreme" in meta["reasons"]


def test_blink_masks_eye_periocular():
    ana = ExpressionAnalyzer(AffectConfig(), NeutralModel("t"))
    au, meta = ana.analyze(_lm(), _eye(phase="closed"), 0.0)
    assert meta["eye_ok"] is False
