"""Shared arousal_physio regression tests."""

from __future__ import annotations

from fusion.baseline import PersonalBaseline
from fusion.config import BaselineConfig, LoadConfig
from fusion.states.arousal import arousal_physio, blink_sign_from_context
from fusion.types import FeatureValue, WindowFeatures


def _feats(**kwargs) -> WindowFeatures:
    return WindowFeatures(
        t=10.0, values={k: FeatureValue(float(v), 0.9) for k, v in kwargs.items()}
    )


def test_blink_sign_context():
    assert blink_sign_from_context(task_segment="2back", engagement_z=0.0) == -1
    assert blink_sign_from_context(task_segment=None, engagement_z=0.0) == +1
    assert blink_sign_from_context(task_segment=None, engagement_z=1.0) == -1


def test_arousal_rises_with_hr():
    bl = PersonalBaseline("t", BaselineConfig(baseline_s=200))
    bl.start_session(0.0)
    for i in range(40):
        bl.observe(
            WindowFeatures(
                t=float(i),
                values={
                    "hr_gated": FeatureValue(70.0, 0.9),
                    "rmssd": FeatureValue(40.0, 0.9),
                    "blink_rate": FeatureValue(16.0, 0.9),
                    "head_speed_mean": FeatureValue(5.0, 0.9),
                    "facial_activity_med": FeatureValue(0.1, 0.9),
                },
            )
        )
    rest = arousal_physio(
        _feats(hr_gated=70.0, rmssd=40.0, blink_rate=16.0, head_speed_mean=5.0, facial_activity_med=0.1),
        bl,
        load_cfg=LoadConfig(),
    )
    high = arousal_physio(
        _feats(hr_gated=95.0, rmssd=20.0, blink_rate=22.0, head_speed_mean=10.0, facial_activity_med=0.5),
        bl,
        load_cfg=LoadConfig(),
    )
    assert rest.z is not None and high.z is not None
    assert high.z > rest.z
