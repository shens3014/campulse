"""Fatigue rule-index tests with synthetic feature trajectories."""

from __future__ import annotations

from fusion.baseline import PersonalBaseline
from fusion.config import BaselineConfig, FatigueConfig
from fusion.states.fatigue import FatigueModel
from fusion.types import FeatureValue, WindowFeatures


def _feats(t: float, **kwargs) -> WindowFeatures:
    values = {k: FeatureValue(float(v), 0.9) for k, v in kwargs.items()}
    return WindowFeatures(t=t, values=values)


def _seed_baseline(bl: PersonalBaseline) -> None:
    bl.start_session(0.0)
    for i in range(40):
        bl.observe(
            _feats(
                float(i),
                perclos=0.03,
                blink_dur_mean=0.15,
                opening_s_mean=0.08,
                long_closure_rate=0.0,
                yawn_rate=0.0,
                nod_rate=0.0,
                gaze_offscreen_ratio=0.1,
                blink_rate=16.0,
            )
        )


def test_fatigue_rises_with_perclos():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=200))
    _seed_baseline(bl)
    model = FatigueModel(FatigueConfig(marked_hold_s=0.0))

    normal = model.estimate(
        _feats(
            50.0,
            perclos=0.03,
            blink_dur_mean=0.15,
            opening_s_mean=0.08,
            long_closure_rate=0.0,
            yawn_rate=0.0,
            nod_rate=0.0,
            gaze_offscreen_ratio=0.1,
            blink_rate=16.0,
        ),
        bl,
    )
    assert normal.level in ("normal", "mild")

    drowsy = model.estimate(
        _feats(
            60.0,
            perclos=0.25,
            blink_dur_mean=0.35,
            opening_s_mean=0.25,
            long_closure_rate=2.0,
            yawn_rate=3.0,
            nod_rate=2.0,
            gaze_offscreen_ratio=0.4,
            blink_rate=22.0,
        ),
        bl,
    )
    assert drowsy.value is not None
    assert drowsy.value > (normal.value or 0)
    assert drowsy.level in ("mild", "marked")
    assert len(drowsy.contributors) <= 3


def test_renormalize_when_features_missing():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=200))
    _seed_baseline(bl)
    model = FatigueModel(FatigueConfig(min_features=2))
    est = model.estimate(
        _feats(50.0, perclos=0.20, blink_dur_mean=0.30),
        bl,
    )
    assert est.level != "insufficient"
    assert est.value is not None


def test_microsleep_alert():
    model = FatigueModel(FatigueConfig(microsleep_s=1.0))
    alert = model.check_microsleep(
        [{"duration_s": 1.3, "t_end": 10.0, "kind": "long_closure"}],
        now=10.5,
    )
    assert alert is not None
    assert alert.closure_s == 1.3
