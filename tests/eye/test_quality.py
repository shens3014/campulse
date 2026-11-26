"""Quality gate hard/soft reason tests."""

from __future__ import annotations

import numpy as np

from eye.config import EyeConfig
from eye.quality import QualityGate
from eye.types import HeadPose, LandmarkFrame


def _lm(ipd: float = 80.0, w: int = 640, h: int = 480) -> LandmarkFrame:
    pts = np.zeros((478, 3), dtype=float)
    # Place iris centers for IPD
    pts[468, :2] = (w * 0.4, h * 0.4)
    pts[473, :2] = (w * 0.4 + ipd, h * 0.4)
    # Spread some face points for ROI
    for i in range(0, 100):
        pts[i, :2] = (w * 0.3 + (i % 10) * 5, h * 0.3 + (i // 10) * 5)
    # Eye landmarks roughly around iris
    for idx in (33, 133, 160, 158, 153, 144, 362, 263, 385, 387, 373, 380):
        pts[idx, :2] = pts[468 if idx < 300 else 473, :2] + np.array([idx % 5, idx % 3])
    return LandmarkFrame(True, pts, np.eye(4), (w, h))


def _frame(w=640, h=480, gray=120):
    return np.full((h, w, 3), gray, dtype=np.uint8)


def test_no_face():
    q = QualityGate(EyeConfig())
    lm = LandmarkFrame(False, np.zeros((0, 3)), None, (640, 480))
    pose = HeadPose(0, 0, 0, "mediapipe", False)
    st = q.evaluate(_frame(), lm, pose)
    assert not st.valid
    assert "no_face" in st.reasons


def test_pose_extreme():
    q = QualityGate(EyeConfig())
    pose = HeadPose(yaw=40, pitch=0, roll=0, source="mediapipe", ok=True)
    st = q.evaluate(_frame(), _lm(), pose)
    assert not st.valid
    assert "pose_extreme" in st.reasons


def test_face_too_small():
    q = QualityGate(EyeConfig(min_ipd_px_blink=40))
    pose = HeadPose(0, 0, 0, "mediapipe", True)
    st = q.evaluate(_frame(), _lm(ipd=20), pose)
    assert not st.valid
    assert "face_too_small" in st.reasons


def test_dark():
    q = QualityGate(EyeConfig())
    pose = HeadPose(0, 0, 0, "mediapipe", True)
    st = q.evaluate(_frame(gray=20), _lm(), pose)
    assert "dark" in st.reasons


def test_valid_ok():
    q = QualityGate(EyeConfig())
    pose = HeadPose(0, 0, 0, "mediapipe", True)
    # Add texture to avoid blur penalty dominating early
    frame = _frame(gray=120).astype(np.uint8)
    rng = np.random.default_rng(0)
    noise = rng.integers(-20, 20, frame.shape, dtype=np.int16)
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    st = q.evaluate(frame, _lm(ipd=90), pose)
    assert st.valid
    assert st.score >= 0.5
