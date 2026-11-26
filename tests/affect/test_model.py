"""Personal affect ridge model smoke test."""

from __future__ import annotations

import numpy as np

from affect.model import PersonalAffectModel


def test_fit_predict_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    ys_v = []
    ys_a = []
    for i in range(20):
        smile = float(rng.uniform(0, 0.5))
        hr = float(70 + rng.normal(0, 5))
        rows.append(
            {
                "expr_valence_mean": smile * 2 - 0.2,
                "smile_ratio": smile,
                "hr_gated": hr,
                "rmssd": 40.0,
                "facial_activity_med": 0.2,
            }
        )
        ys_v.append(smile * 2 - 0.2 + rng.normal(0, 0.05))
        ys_a.append((hr - 70) / 10.0 + rng.normal(0, 0.05))
    model = PersonalAffectModel("t", alpha=1.0)
    report = model.fit(rows, ys_v, ys_a, min_spearman=0.0)
    assert model.is_fitted
    pred = model.predict(rows[0])
    assert pred is not None
    path = tmp_path / "affect.json"
    model.save(path)
    loaded = PersonalAffectModel.load(path)
    assert loaded.is_fitted
    p2 = loaded.predict(rows[0])
    assert abs(p2["valence"] - pred["valence"]) < 1e-6
