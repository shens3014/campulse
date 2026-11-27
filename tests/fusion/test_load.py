"""A4 engagement / load rule-index tests."""

from __future__ import annotations

from fusion.baseline import PersonalBaseline
from fusion.config import BaselineConfig, LoadConfig
from fusion.config import FusionConfig, LoadConfig
from fusion.states.load import LoadModel, _quadrant


def test_fusion_config_round_trips_load_settings(tmp_path):
    assert isinstance(FusionConfig().load, LoadConfig)
    config = FusionConfig(load=LoadConfig(block_s=42.0))
    path = config.save(tmp_path / "fusion.json")

    restored = FusionConfig.load(path)
    assert restored.load.block_s == 42.0
    assert restored.save(tmp_path / "roundtrip.json").read_bytes() == path.read_bytes()
from fusion.types import FeatureValue, WindowFeatures


def _feats(t: float, **kwargs) -> WindowFeatures:
    return WindowFeatures(
        t=t, values={k: FeatureValue(float(v), 0.9) for k, v in kwargs.items()}
    )


def _seed(bl: PersonalBaseline) -> None:
    bl.start_session(0.0)
    for i in range(40):
        bl.observe(
            _feats(
                float(i),
                gaze_offscreen_ratio=0.1,
                gaze_bcea=0.02,
                direction_switch_rate=10.0,
                head_speed_mean=5.0,
                hr_gated=70.0,
                rmssd=40.0,
                blink_rate=16.0,
            )
        )


def test_quadrant_mapping():
    assert _quadrant(1.0, 0.0, 0.5) == "focused"
    assert _quadrant(1.0, 1.0, 0.5) == "high_load_engaged"
    assert _quadrant(-1.0, 1.0, 0.5) == "tense_distracted"
    assert _quadrant(-1.0, -1.0, 0.5) == "mind_wander"


def test_high_load_vs_rest():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=200))
    _seed(bl)
    model = LoadModel(LoadConfig(high_th=0.5))

    rest = model.estimate(
        _feats(
            50.0,
            gaze_offscreen_ratio=0.1,
            gaze_bcea=0.02,
            direction_switch_rate=10.0,
            head_speed_mean=5.0,
            hr_gated=70.0,
            rmssd=40.0,
            blink_rate=16.0,
        ),
        bl,
    )
    busy = model.estimate(
        _feats(
            60.0,
            gaze_offscreen_ratio=0.05,
            gaze_bcea=0.005,
            direction_switch_rate=4.0,
            head_speed_mean=2.0,
            hr_gated=85.0,
            rmssd=20.0,
            blink_rate=10.0,
        ),
        bl,
    )
    assert busy.engagement_z is not None and rest.engagement_z is not None
    assert busy.load_z is not None and rest.load_z is not None
    assert busy.engagement_z >= rest.engagement_z - 0.1
    assert busy.load_z > rest.load_z


def test_away_when_offscreen():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=200))
    _seed(bl)
    model = LoadModel(LoadConfig(offscreen_away_th=0.7))
    est = model.estimate(
        _feats(50.0, gaze_offscreen_ratio=0.9, hr_gated=70.0),
        bl,
        face_present=True,
    )
    assert est.label == "away"


def test_no_face_away():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=200))
    _seed(bl)
    model = LoadModel()
    est = model.estimate(_feats(50.0, hr_gated=70.0), bl, face_present=False)
    assert est.label == "away"
