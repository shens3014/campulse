"""Personal baseline robust z-score tests."""

from __future__ import annotations

from fusion.baseline import PersonalBaseline
from fusion.config import BaselineConfig
from fusion.types import FeatureValue, WindowFeatures


def _feats(t: float, **kwargs) -> WindowFeatures:
    values = {k: FeatureValue(float(v), 1.0) for k, v in kwargs.items()}
    return WindowFeatures(t=t, values=values)


def test_z_score_and_clip():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=100, z_clip=4.0))
    bl.start_session(0.0)
    for i in range(20):
        bl.observe(_feats(float(i), perclos=0.05 + 0.001 * (i % 3)))
    z0 = bl.z("perclos", 0.05)
    assert z0 is not None
    assert abs(z0) < 2.0
    z_big = bl.z("perclos", 10.0)
    assert z_big is not None
    assert z_big == 4.0  # clipped


def test_warming_until_enough_samples():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=100))
    bl.start_session(0.0)
    assert not bl.ready(["perclos"])
    for i in range(5):
        bl.observe(_feats(float(i), perclos=0.04))
    assert bl.ready(["perclos"])


def test_save_load_roundtrip(tmp_path):
    bl = PersonalBaseline("test", BaselineConfig())
    bl.start_session(0.0)
    for i in range(10):
        bl.observe(_feats(float(i), perclos=0.03, blink_rate=15.0), rest=True)
    path = tmp_path / "bl.json"
    bl.save(path)
    loaded = PersonalBaseline.load("test", path)
    assert loaded.n_windows >= 1
    assert "perclos" in loaded.cross["global"]
