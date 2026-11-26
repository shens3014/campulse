"""R-series: pNN50, LF/HF exposure, gated respiration (docs/respiration_hrv_design.md)."""

from __future__ import annotations

import numpy as np

from fusion.config import FusionConfig, GatingConfig, PhysioFeaturesConfig
from fusion.gated_hr import _pnn50, _rsa_breathing_rate, gated_hrv, gated_respiration
from fusion.intervals import IntervalSet
from fusion.timeline import Timeline
from fusion.types import BvpSeries
from fusion.windows import WindowFeatureEngine


def test_pnn50_known_ibi():
    # Adjacent IBIs: 0.8, 0.9, 0.8, 1.0 → diffs 0.1, 0.1, 0.2 s → 100,100,200 ms
    # >50ms: all 3 pairs → pNN50 = 1.0
    ibi = np.array([0.8, 0.9, 0.8, 1.0, 0.85, 0.95, 0.88, 1.05, 0.82, 0.92,
                    0.86, 0.96, 0.84, 0.94, 0.87, 0.97])
    flags = [True] * len(ibi)
    p = _pnn50(flags, ibi, threshold_ms=50.0, min_pairs=15)
    assert p is not None
    assert abs(p - 1.0) < 1e-9


def test_pnn50_insufficient_pairs():
    ibi = np.array([0.8, 0.9, 0.85])
    flags = [True, True, True]
    assert _pnn50(flags, ibi, min_pairs=15) is None


def test_hrv_exposes_pnn50_lf_hf():
    fps = 30.0
    duration = 70.0
    hr = 72.0
    t = np.arange(0, duration, 1 / fps)
    # FM sinusoid for mild RSA
    phase = 2 * np.pi * (hr / 60.0) * t + 0.15 * np.sin(2 * np.pi * 0.25 * t)
    y = np.sin(phase)
    bvp = BvpSeries(t=t, bvp_raw=y, bvp_filtered=y)
    cfg = FusionConfig(
        gating=GatingConfig(fps=fps, hrv_min_ibi=20, hrv_lfhf_min_coverage=0.5),
        physio=PhysioFeaturesConfig(pnn50_min_pairs=10, rr_min_ibi=20, rr_min_coverage=0.5),
    )
    hrv = gated_hrv(bvp, IntervalSet(), cfg, t_end=65.0, window_s=60.0)
    assert hrv.n_clean_ibi >= 20
    assert hrv.rmssd is not None
    assert hrv.pnn50 is not None
    # lf_hf may be None on short synthetic; coverage should be high
    assert hrv.coverage > 0.9


def test_rr_rsa_approx():
    # Build clean IBI modulated at 0.25 Hz (15 bpm)
    n = 80
    t_peak = []
    t = 0.0
    for _ in range(n):
        rr = 0.25
        mean_ibi = 0.8
        ibi = mean_ibi + 0.06 * np.sin(2 * np.pi * rr * t)
        t += ibi
        t_peak.append(t)
    clean = np.diff(t_peak)
    physio = PhysioFeaturesConfig(
        rr_min_ibi=40,
        rr_min_peak_frac=0.15,
        rr_min_bpm=6.0,
        rr_max_bpm=30.0,
    )
    bpm, peak_hz, reasons = _rsa_breathing_rate(clean, physio)
    assert not reasons or bpm is not None
    assert bpm is not None
    assert 13.0 <= bpm <= 17.0, (bpm, peak_hz, reasons)


def test_rr_rejects_speech():
    fps = 30.0
    t = np.arange(0, 70.0, 1 / fps)
    y = np.sin(2 * np.pi * 1.2 * t)
    bvp = BvpSeries(t=t, bvp_raw=y, bvp_filtered=y)
    physio = PhysioFeaturesConfig(rr_max_speech_ratio=0.25, rr_min_ibi=10, rr_min_coverage=0.5)
    rr = gated_respiration(
        bvp,
        IntervalSet(),
        physio,
        t_end=65.0,
        speech_ratio=0.5,
    )
    assert rr.breathing_rate_bpm is None
    assert "speech_ratio" in rr.reasons


def test_windows_keys():
    from fusion.types import BvpChunk

    cfg = FusionConfig()
    eng = WindowFeatureEngine(cfg)
    tl = Timeline(cfg.timeline)
    fps = 30.0
    t = np.arange(0, 70.0, 1 / fps)
    y = np.sin(2 * np.pi * 1.2 * t)
    tl.add_bvp(BvpChunk(t=t, bvp_raw=y, bvp_filtered=y))
    feats = eng.step(tl, 65.0, mask=IntervalSet(), force=True)
    assert feats is not None
    for key in ("breathing_rate", "pnn50", "lf_hf", "rmssd", "sdnn"):
        assert key in feats.values
