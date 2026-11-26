"""Gated HR / HRV unit tests with synthetic BVP."""

from __future__ import annotations

import numpy as np

from fusion.config import GatingConfig
from fusion.gated_hr import GatedHRTracker, gated_hr, gated_hrv
from fusion.intervals import IntervalSet
from fusion.types import BvpSeries


def _sine_bvp(hr_bpm: float = 72.0, duration_s: float = 20.0, fps: float = 30.0, noise: float = 0.05):
    t = np.arange(0, duration_s, 1 / fps)
    y = np.sin(2 * np.pi * (hr_bpm / 60.0) * t)
    rng = np.random.default_rng(0)
    y = y + rng.normal(0, noise, size=len(y))
    return BvpSeries(t=t, bvp_raw=y, bvp_filtered=y)


def test_gated_hr_recovers_clean_sine():
    bvp = _sine_bvp(72.0, 20.0)
    # Short blink-like masks
    mask = IntervalSet([(2.0, 2.25), (5.0, 5.2), (8.0, 8.3)])
    cfg = GatingConfig(fps=30.0, hr_window_s=10.0, min_coverage=0.7)
    g = gated_hr(bvp, mask, cfg, t_end=15.0)
    assert g.hr is not None
    assert abs(g.hr - 72.0) < 3.0
    assert g.coverage > 0.7
    assert g.method in ("welch_interp", "lombscargle")


def test_noise_in_mask_hurts_ungated_more():
    fps = 30.0
    bvp = _sine_bvp(72.0, 20.0, fps=fps, noise=0.02)
    # Inject huge spikes in artifact windows
    mask = IntervalSet([(3.0, 4.0), (7.0, 8.0), (11.0, 12.0)])
    m = mask.mask_samples(bvp.t)
    noisy = bvp.bvp_raw.copy()
    rng = np.random.default_rng(1)
    noisy[m] = rng.normal(0, 5.0, size=int(m.sum()))
    bvp_n = BvpSeries(t=bvp.t, bvp_raw=noisy, bvp_filtered=noisy)

    cfg = GatingConfig(fps=fps, hr_window_s=12.0)
    g = gated_hr(bvp_n, mask, cfg, t_end=14.0)
    # Ungated on same window
    from fusion.gated_hr import ungated_hr

    sel = (bvp_n.t >= 2.0) & (bvp_n.t < 14.0)
    raw_series = BvpSeries(
        t=bvp_n.t[sel], bvp_raw=bvp_n.bvp_raw[sel], bvp_filtered=bvp_n.bvp_filtered[sel]
    )
    hr_raw, _ = ungated_hr(raw_series, cfg)
    assert g.hr is not None
    assert abs(g.hr - 72.0) < 4.0
    # Raw may be fine or worse; gated should stay close
    if hr_raw is not None:
        assert abs(g.hr - 72.0) <= abs(hr_raw - 72.0) + 2.0


def test_low_coverage_stale_then_none():
    bvp = _sine_bvp(72.0, 20.0)
    # Mask most of the window
    mask = IntervalSet([(5.0, 14.5)])
    cfg = GatingConfig(fps=30.0, hr_window_s=10.0, min_coverage=0.7, stale_max_s=5.0)
    tr = GatedHRTracker(cfg)
    # Establish a good reading first
    g0 = tr.estimate(bvp, IntervalSet(), t_end=10.0)
    assert g0.hr is not None
    g1 = tr.estimate(bvp, mask, t_end=15.0)
    assert g1.stale
    assert g1.method == "stale"
    assert g1.hr == g0.hr
    g2 = tr.estimate(bvp, mask, t_end=22.0)
    assert g2.hr is None
    assert g2.method == "none"


def test_hrv_rejects_masked_ibi():
    fps = 30.0
    # Clean ~75 bpm for 90 s so we have enough IBIs
    bvp = _sine_bvp(75.0, 90.0, fps=fps, noise=0.01)
    # Mask a stretch that will invalidate some IBIs
    mask = IntervalSet([(20.0, 25.0), (40.0, 42.0)])
    cfg = GatingConfig(fps=fps, hrv_min_ibi=20, hrv_window_s=60.0)
    h = gated_hrv(bvp, mask, cfg, t_end=80.0)
    assert h.n_clean_ibi >= 20
    assert h.rmssd is not None
    assert h.sdnn is not None
    # Heavy mask → fewer clean IBIs
    heavy = IntervalSet([(10.0, 70.0)])
    h2 = gated_hrv(bvp, heavy, cfg, t_end=80.0)
    assert h2.n_clean_ibi < h.n_clean_ibi
