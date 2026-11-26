"""Neutral face + pose correction tests."""

from __future__ import annotations

import numpy as np

from affect.au_map import AU_NAMES
from affect.config import AffectConfig
from affect.neutral import NeutralModel


def test_pose_correction_removes_linear_bias():
    cfg = AffectConfig()
    m = NeutralModel("t", cfg)
    # Inject known pose coef: AU0 rises with yaw
    m.pose_coef[0] = np.array([0.01, 0.0, 0.0])
    m.neutral[:] = 0.1
    m.full_scale[:] = 0.5
    m.calibrated = True
    m._fitted_pose = True
    raw = np.full(len(AU_NAMES), 0.2)
    raw[0] = 0.2 + 0.01 * 10.0  # yaw=10 contribution
    hat = m.correct_pose(raw, yaw=10.0, pitch=0.0)
    assert abs(hat[0] - 0.2) < 1e-6


def test_activation_zero_at_neutral():
    m = NeutralModel("t", AffectConfig())
    m.neutral[:] = 0.2
    m.full_scale[:] = 0.5
    m._fitted_pose = True
    raw = np.full(len(AU_NAMES), 0.2)
    act = m.activation(raw, 0.0, 0.0)
    assert np.allclose(act, 0.0, atol=1e-6)


def test_online_update_does_not_absorb_sustained_expression():
    m = NeutralModel("t", AffectConfig(online_update_beta=0.5, online_update_every_s=0.0))
    m.neutral[:] = 0.1
    m.full_scale[:] = 0.5
    m.calibrated = True
    m._fitted_pose = True
    # High expression frames marked calm=False should not update
    high = np.full(len(AU_NAMES), 0.8)
    for t in range(100):
        m.update_online(high, 0.0, 0.0, float(t), face_calm=False)
    assert np.allclose(m.neutral, 0.1)


def test_fit_from_calibration_smoke():
    samples = []
    for i in range(40):
        samples.append(
            {
                "step": "neutral",
                "au_raw": np.full(len(AU_NAMES), 0.1),
                "yaw": 0.0,
                "pitch": 0.0,
            }
        )
    for i in range(30):
        samples.append(
            {
                "step": "pose",
                "au_raw": np.full(len(AU_NAMES), 0.1 + 0.001 * i),
                "yaw": float(i - 15),
                "pitch": 0.0,
            }
        )
    for rnd in (0, 1):
        for au_i, name in enumerate(AU_NAMES[:9]):
            raw = np.full(len(AU_NAMES), 0.1)
            raw[au_i] = 0.7
            for _ in range(10):
                samples.append(
                    {
                        "step": f"posed_{name}",
                        "round": rnd,
                        "au_raw": raw.copy(),
                        "yaw": 0.0,
                        "pitch": 0.0,
                    }
                )
    for i in range(20):
        samples.append(
            {
                "step": "neutral_retest",
                "au_raw": np.full(len(AU_NAMES), 0.1),
                "yaw": 0.0,
                "pitch": 0.0,
            }
        )
    m = NeutralModel("t")
    report = m.fit_from_calibration(samples)
    assert m.calibrated
    assert report["n_actions"] >= 9
