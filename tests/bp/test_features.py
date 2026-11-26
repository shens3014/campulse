"""BP feature extraction unit tests with synthetic BVP."""

from __future__ import annotations

import json

import numpy as np

from bp.features import (
    FEATURE_NAMES,
    FEATURE_NAMES_V2,
    extract_features_from_bvp,
    extract_features_from_session,
    features_to_vector,
)
from fusion.intervals import IntervalSet


def _sine(hr_bpm: float = 72.0, duration_s: float = 30.0, fps: float = 30.0, noise: float = 0.02):
    t = np.arange(0, duration_s, 1 / fps)
    rng = np.random.default_rng(0)
    y = np.sin(2 * np.pi * (hr_bpm / 60.0) * t) + rng.normal(0, noise, size=len(t))
    return t, y


def test_v1_keys_and_peak_count():
    t, y = _sine(72.0, 30.0)
    f = extract_features_from_bvp(y, t, hr=72.0, sqi=0.8, hrv={"sdnn": 40, "rmssd": 30})
    assert list(f) == FEATURE_NAMES
    assert f["hr_fft"] == 72.0
    assert f["sqi"] == 0.8
    assert f["sdnn"] == 40.0
    # 72 bpm over 30 s ≈ 36 beats
    assert 30 <= f["peak_count"] <= 40
    assert f["rise_time_mean"] > 0
    assert f["pulse_width_mean"] > 0
    assert abs(f["bvp_skew"]) < 0.5


def test_missing_hrv_values_are_nan():
    t, y = _sine()
    f = extract_features_from_bvp(y, t, hrv={"pnn50": None, "LF/HF": "bad"})
    assert np.isnan(f["pnn50"])
    assert np.isnan(f["lf_hf"])
    assert np.isnan(f["hr_fft"])


def test_short_signal_peak_features_nan():
    t, y = _sine(duration_s=1.0)
    f = extract_features_from_bvp(y, t)
    assert np.isnan(f["peak_count"])


def test_fps_inferred_from_timestamps():
    t, y = _sine(60.0, 30.0, fps=15.0)
    f = extract_features_from_bvp(y, t)
    # 60 bpm over 30 s ≈ 30 beats; wrong fps would distort refractory window
    assert 25 <= f["peak_count"] <= 33


def test_mask_switches_to_v2_and_sets_artifact_ratio():
    t, y = _sine(72.0, 60.0)
    mask = IntervalSet([(10.0, 16.0)])
    f = extract_features_from_bvp(y, t, hr=72.0, mask=mask)
    assert list(f) == FEATURE_NAMES_V2
    assert abs(f["artifact_ratio"] - 0.1) < 0.01


def test_masked_spikes_excluded_from_distribution():
    t, y = _sine(72.0, 60.0)
    mask = IntervalSet([(10.0, 16.0)])
    noisy = y.copy()
    noisy[mask.mask_samples(t)] = 50.0
    gated = extract_features_from_bvp(noisy, t, mask=mask)
    ungated = extract_features_from_bvp(noisy, t)
    assert gated["bvp_range"] < 3.0
    assert ungated["bvp_range"] > 40.0


def test_bool_mask_matches_interval_mask():
    t, y = _sine(72.0, 60.0)
    mask = IntervalSet([(10.0, 16.0)])
    a = extract_features_from_bvp(y, t, mask=mask)
    b = extract_features_from_bvp(y, t, mask=mask.mask_samples(t))
    assert a["artifact_ratio"] == b["artifact_ratio"]
    assert a["bvp_std"] == b["bvp_std"]


def test_features_to_vector_order_and_version():
    feats = {name: float(i) for i, name in enumerate(FEATURE_NAMES_V2)}
    v1 = features_to_vector(feats)
    v2 = features_to_vector(feats, version="v2")
    assert v1.shape == (len(FEATURE_NAMES),)
    assert v2.shape == (len(FEATURE_NAMES_V2),)
    np.testing.assert_array_equal(v2, np.arange(len(FEATURE_NAMES_V2), dtype=float))


def test_extract_from_session_dir(tmp_path):
    t, y = _sine(72.0, 20.0)
    (tmp_path / "rppg_summary.json").write_text(
        json.dumps({"hr": 71.5, "SQI": 0.7, "hrv": {"rmssd": 25.0}})
    )
    lines = ["timestamp,bvp"] + [f"{ti:.5f},{yi:.6f}" for ti, yi in zip(t, y)]
    (tmp_path / "bvp.csv").write_text("\n".join(lines) + "\n")
    f = extract_features_from_session(tmp_path)
    assert f["hr_fft"] == 71.5
    assert f["sqi"] == 0.7
    assert f["rmssd"] == 25.0
    assert np.isfinite(f["peak_count"])
