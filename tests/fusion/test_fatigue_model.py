"""Personal fatigue ridge unit tests."""

from __future__ import annotations

import numpy as np

from fusion.baseline import PersonalBaseline
from fusion.config import FatigueConfig, FusionConfig
from fusion.model_fatigue import PersonalFatigueModel, fi_to_kss
from fusion.states.fatigue import FatigueModel
from fusion.types import FeatureValue, WindowFeatures


def test_fi_to_kss_knots():
    assert fi_to_kss(0.0) == 3.0
    assert fi_to_kss(1.0) == 5.0
    assert fi_to_kss(2.0) == 7.0
    assert fi_to_kss(3.0) == 9.0
    assert 5.0 < fi_to_kss(1.5) < 7.0


def test_personal_fit_enable_on_monotonic():
    rng = np.random.default_rng(0)
    names = ["perclos", "blink_dur_mean", "yawn_rate", "nod_rate", "blink_rate"]
    rows = []
    kss = []
    sessions = []
    for s in range(8):
        for i in range(6):
            level = (s % 5) + 2  # 2..6 spread
            row = {n: float(level + rng.normal(0, 0.1)) for n in names}
            rows.append(row)
            kss.append(float(level + 1))  # 3..7
            sessions.append(f"sess{s}")
    model = PersonalFatigueModel("t", feature_names=names)
    report = model.fit(
        rows,
        kss,
        session_ids=sessions,
        min_spearman=0.3,
        min_samples=30,
        min_sessions=6,
        min_kss_unique=4,
        require_better_than_rule=False,
    )
    assert model.is_fitted
    assert report["n_samples"] == 48
    pred = model.predict(rows[0])
    assert pred is not None
    assert 1.0 <= pred <= 9.0


def test_fatigue_model_uses_personal(tmp_path):
    names = ["perclos", "blink_dur_mean", "opening_s_mean", "long_closure_rate",
             "yawn_rate", "nod_rate", "gaze_offscreen_ratio", "blink_rate"]
    rows = []
    kss = []
    sessions = []
    for s in range(8):
        for i in range(5):
            lv = 2 + (s % 5)
            rows.append({n: float(lv) for n in names})
            kss.append(float(lv + 1))
            sessions.append(f"s{s}")
    personal = PersonalFatigueModel("t", feature_names=names)
    personal.fit(
        rows,
        kss,
        session_ids=sessions,
        min_spearman=0.2,
        min_samples=30,
        min_sessions=6,
        min_kss_unique=4,
        require_better_than_rule=False,
    )
    assert personal.enabled

    path = tmp_path / "fatigue.json"
    personal.save(path)
    loaded = PersonalFatigueModel.load(path)
    assert loaded.enabled

    # Baseline ready with matching features
    from fusion.config import BaselineConfig

    cfg = FusionConfig(fatigue=FatigueConfig(prefer_personal=True, min_features=3))
    base = PersonalBaseline("t", BaselineConfig(baseline_s=200))
    base.start_session(0.0)
    for i in range(50):
        vals = {n: FeatureValue(3.0 + 0.01 * (i % 3), 1.0) for n in names}
        base.observe(WindowFeatures(t=float(i), values=vals))
    assert base.ready(names)

    model = FatigueModel(cfg, personal=loaded)
    feats = WindowFeatures(t=100.0, values={n: FeatureValue(5.0, 1.0) for n in names})
    est = model.estimate(feats, base)
    assert est.model == "fatigue_ridge_v1"
    assert est.scale == "kss"
    assert est.value is not None
