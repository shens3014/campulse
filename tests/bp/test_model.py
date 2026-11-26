"""PersonalBPModel ridge fit / predict / persistence tests."""

from __future__ import annotations

import numpy as np
import pytest

from bp.features import FEATURE_NAMES, FEATURE_NAMES_V2
from bp.model import PersonalBPModel


def _rows(n: int = 20, *, names=FEATURE_NAMES, seed: int = 0):
    """Synthetic sessions where SBP/DBP depend linearly on hr_bpm and rmssd."""
    rng = np.random.default_rng(seed)
    rows, sbp, dbp = [], [], []
    for _ in range(n):
        row = {name: float(rng.normal()) for name in names}
        row["sqi"] = 0.9
        row["hr_bpm"] = float(rng.uniform(60, 90))
        row["rmssd"] = float(rng.uniform(20, 60))
        rows.append(row)
        sbp.append(80 + 0.5 * row["hr_bpm"] - 0.2 * row["rmssd"])
        dbp.append(50 + 0.3 * row["hr_bpm"] - 0.1 * row["rmssd"])
    return rows, sbp, dbp


def test_fit_recovers_linear_relation():
    rows, sbp, dbp = _rows(30)
    m = PersonalBPModel("t", alpha=0.01)
    rep = m.fit(rows, sbp, dbp)
    assert rep.n_used == 30
    assert rep.sbp_mae < 1.0
    assert rep.dbp_mae < 1.0
    out = m.predict(rows[0])
    assert abs(out["sbp"] - sbp[0]) < 1.5
    assert out["accepted"] is True


def test_fit_requires_three_samples():
    rows, sbp, dbp = _rows(2)
    with pytest.raises(ValueError, match="at least 3"):
        PersonalBPModel("t").fit(rows, sbp, dbp)


def test_length_mismatch_raises():
    rows, sbp, dbp = _rows(5)
    with pytest.raises(ValueError, match="mismatch"):
        PersonalBPModel("t").fit(rows, sbp[:-1], dbp)


def test_low_sqi_rows_filtered():
    rows, sbp, dbp = _rows(10)
    for r in rows[:4]:
        r["sqi"] = 0.1
    rep = PersonalBPModel("t", min_sqi=0.5).fit(rows, sbp, dbp)
    assert rep.n_samples == 10
    assert rep.n_used == 6


def test_too_few_after_sqi_filter_raises():
    rows, sbp, dbp = _rows(5)
    for r in rows[:3]:
        r["sqi"] = 0.1
    with pytest.raises(ValueError, match="SQI"):
        PersonalBPModel("t", min_sqi=0.5).fit(rows, sbp, dbp)


def test_predict_low_sqi_not_accepted_and_nan_imputed():
    rows, sbp, dbp = _rows(10)
    m = PersonalBPModel("t")
    m.fit(rows, sbp, dbp)
    probe = dict(rows[0])
    probe["sqi"] = 0.2
    probe["pnn50"] = float("nan")
    out = m.predict(probe)
    assert out["accepted"] is False
    assert np.isfinite(out["sbp"]) and np.isfinite(out["dbp"])


def test_predict_unfitted_raises():
    with pytest.raises(RuntimeError):
        PersonalBPModel("t").predict({})


def test_v2_feature_names_fit_and_predict():
    rows, sbp, dbp = _rows(12, names=FEATURE_NAMES_V2)
    m = PersonalBPModel("t", feature_names=FEATURE_NAMES_V2)
    m.fit(rows, sbp, dbp)
    assert m.mean_.shape == (len(FEATURE_NAMES_V2),)
    out = m.predict(rows[0])
    assert np.isfinite(out["sbp"])


def test_save_load_roundtrip(tmp_path):
    rows, sbp, dbp = _rows(10)
    m = PersonalBPModel("t", alpha=2.0)
    m.fit(rows, sbp, dbp)
    path = m.save(tmp_path / "m.json")
    m2 = PersonalBPModel.load(path)
    assert m2.alpha == 2.0
    assert m2.feature_names == m.feature_names
    a, b = m.predict(rows[3]), m2.predict(rows[3])
    assert a["sbp"] == pytest.approx(b["sbp"])
    assert a["dbp"] == pytest.approx(b["dbp"])


def test_save_unfitted_raises(tmp_path):
    with pytest.raises(RuntimeError):
        PersonalBPModel("t").save(tmp_path / "m.json")
