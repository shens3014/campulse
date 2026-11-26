"""A13 paced-breathing phase and pulse-interval lock score.

The pacer is open-loop. The score is the share of 0.04–0.40 Hz power that sits
in a narrow band around the pacer frequency. It is not a treatment outcome.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fusion.config import BreathingCoachConfig


def breaths_per_min(inhale_s: float, exhale_s: float) -> float:
    return 60.0 / (inhale_s + exhale_s)


def validate_pace(inhale_s: float, exhale_s: float) -> float:
    if inhale_s <= 0 or exhale_s <= 0:
        raise ValueError("吸气和呼气时长必须为正")
    bpm = breaths_per_min(inhale_s, exhale_s)
    if not 4.5 <= bpm <= 7.5:
        raise ValueError(f"节拍合起来是 {bpm:.2f} 次/分，需要落在 4.5–7.5 次/分")
    return bpm


def pace_phase(t: float, inhale_s: float, exhale_s: float) -> tuple[str, float]:
    validate_pace(inhale_s, exhale_s)
    period = inhale_s + exhale_s
    x = float(t) % period
    if x < inhale_s:
        return "inhale", (x / inhale_s) if inhale_s else 0.0
    return "exhale", ((x - inhale_s) / exhale_s) if exhale_s else 0.0


@dataclass
class LockResult:
    lock: float | None
    reasons: list[str]


def pace_lock(
    clean_ibi_s,
    target_hz: float,
    *,
    coverage: float = 1.0,
    speech_ratio: float | None = 0.0,
    motion_ratio: float | None = 0.0,
    config: BreathingCoachConfig | None = None,
    min_ibi: int | None = None,
) -> LockResult:
    cfg = config or BreathingCoachConfig()
    need = cfg.min_ibi if min_ibi is None else min_ibi
    if clean_ibi_s is None:
        return LockResult(None, ["short"])
    if speech_ratio is not None and speech_ratio > cfg.max_speech_ratio:
        return LockResult(None, ["speech"])
    if motion_ratio is not None and motion_ratio > cfg.max_motion_ratio:
        return LockResult(None, ["motion"])
    if coverage < cfg.min_coverage:
        return LockResult(None, ["low_coverage"])

    ibi = np.asarray(clean_ibi_s, dtype=float)
    ibi = ibi[np.isfinite(ibi) & (ibi > 0.3) & (ibi < 2.0)]
    if len(ibi) < need:
        return LockResult(None, ["short"])
    times = np.cumsum(ibi)
    if float(times[-1]) < 20.0:
        return LockResult(None, ["short"])

    from scipy.interpolate import CubicSpline
    from scipy.signal import welch

    fs = float(cfg.resample_hz)
    grid = np.arange(0.0, float(times[-1]), 1.0 / fs)
    if len(grid) < 32:
        return LockResult(None, ["short"])
    signal = CubicSpline(times, ibi)(grid)
    nperseg = min(len(signal), max(256, int(fs * 32)))
    nperseg = max(16, min(nperseg, len(signal)))
    freqs, power = welch(signal, fs=fs, nperseg=nperseg)
    denom = (freqs >= cfg.spectrum_low_hz) & (freqs <= cfg.spectrum_high_hz)
    numer = (freqs >= target_hz - cfg.band_half_width_hz) & (freqs <= target_hz + cfg.band_half_width_hz)
    denom_power = float(np.sum(power[denom]))
    if denom_power < 1e-18:
        return LockResult(None, ["flat_spectrum"])
    lock = float(np.clip(np.sum(power[numer]) / denom_power, 0.0, 1.0))
    return LockResult(lock, [])


def synthetic_ibi(freq_hz: float, n: int = 90, mean: float = 0.85, amp: float = 0.08) -> np.ndarray:
    """Beat intervals whose length oscillates at freq_hz. For tests."""
    out = []
    t = 0.0
    for _ in range(n):
        ibi = mean * (1.0 + amp * np.sin(2.0 * np.pi * freq_hz * t))
        ibi = float(np.clip(ibi, 0.45, 1.4))
        out.append(ibi)
        t += ibi
    return np.asarray(out, dtype=float)
