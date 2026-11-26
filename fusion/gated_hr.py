"""Gated HR / HRV / respiration from BVP + artifact mask (§6.4–6.5, R-series)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt, lombscargle, welch

from fusion.config import FusionConfig, GatingConfig, PhysioFeaturesConfig
from fusion.intervals import IntervalSet
from fusion.types import BvpSeries

Method = Literal["welch_interp", "lombscargle", "stale", "none"]
RRMethod = Literal["rsa_welch", "heartpy", "bvp_welch", "none"]


@dataclass
class GatedHR:
    hr: float | None
    sqi: float | None
    coverage: float
    method: Method
    stale: bool
    hr_raw: float | None = None
    sqi_raw: float | None = None
    t_end: float | None = None


@dataclass
class GatedHRV:
    rmssd: float | None
    sdnn: float | None
    n_clean_ibi: int
    lf_hf: float | None
    coverage: float
    pnn50: float | None = None
    t_end: float | None = None
    clean_ibi_s: np.ndarray | None = None
    clean_flags: list[bool] | None = None


@dataclass
class GatedRespiration:
    breathing_rate_bpm: float | None
    method: RRMethod
    coverage: float
    n_clean_ibi: int
    reasons: list[str] = field(default_factory=list)
    peak_hz: float | None = None
    t_end: float | None = None


def _bandpass(x: np.ndarray, fs: float, low: float = 0.5, high: float = 3.0) -> np.ndarray:
    if len(x) < 12 or fs <= 0:
        return x
    b, a = butter(3, [low, high], fs=fs, btype="band")
    return filtfilt(b, a, x)


def _welch_hr(y: np.ndarray, sr: float, lo_bpm: float = 30.0, hi_bpm: float = 180.0) -> float | None:
    if len(y) < int(sr * 2):
        return None
    try:
        from rppg.main import get_hr

        return float(get_hr(y, sr=sr, min=lo_bpm, max=hi_bpm))
    except Exception:
        pass
    f, pxx = welch(y, sr, nperseg=min(len(y) - 1, max(16, int(256 / 30 * sr))))
    band = (f >= lo_bpm / 60.0) & (f <= hi_bpm / 60.0)
    if not np.any(band):
        return None
    fb, pb = f[band], pxx[band]
    return float(fb[np.argmax(pb)] * 60.0)


def _sqi(y: np.ndarray, sr: float) -> float:
    try:
        from rppg.main import SQI

        return float(SQI(y, sr=sr))
    except Exception:
        pass
    # Autocorr peak fallback (same idea as open-rppg)
    n = len(y)
    if n < 2:
        return 0.0
    s = y - np.mean(y)
    s = s / (np.std(s) + 1e-8)
    ac = np.correlate(s, s, mode="full")[n - 1 :]
    ac = ac / (ac[0] + 1e-12)
    min_lag = max(1, int(sr / 3.0))
    max_lag = min(len(ac) - 1, int(sr / 0.5))
    if min_lag >= max_lag:
        return 0.0
    return float(np.clip(np.max(ac[min_lag : max_lag + 1]), 0.0, 1.0))


def _longest_masked_gap(mask_bool: np.ndarray, t: np.ndarray) -> float:
    """Longest contiguous masked duration in seconds."""
    n = len(mask_bool)
    longest = 0.0
    i = 0
    while i < n:
        if not mask_bool[i]:
            i += 1
            continue
        j = i + 1
        while j < n and mask_bool[j]:
            j += 1
        t0 = t[i]
        t1 = t[j - 1] if j > i else t[i]
        if j < n:
            t1 = t[j]
        longest = max(longest, float(t1 - t0))
        i = j
    return longest


def _interpolate_masked(t: np.ndarray, y: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    """Cubic spline fill masked samples from clean neighbors."""
    clean = ~mask_bool
    if clean.sum() < 4:
        out = y.copy()
        out[mask_bool] = np.nan
        return out
    cs = CubicSpline(t[clean], y[clean], extrapolate=False)
    out = y.copy()
    filled = cs(t[mask_bool])
    out[mask_bool] = filled
    # Extrapolation edges → leave as nearest clean
    nan_i = np.where(~np.isfinite(out))[0]
    if len(nan_i):
        good = np.where(np.isfinite(out))[0]
        if len(good):
            for i in nan_i:
                j = good[np.argmin(np.abs(good - i))]
                out[i] = out[j]
    return out


def _lomb_hr(t: np.ndarray, y: np.ndarray, lo_hz: float = 0.5, hi_hz: float = 3.0) -> float | None:
    if len(t) < 16:
        return None
    freqs = np.linspace(lo_hz, hi_hz, 512)
    w = 2 * np.pi * freqs
    try:
        pgram = lombscargle(t - t[0], y - np.mean(y), w, normalize=True)
    except Exception:
        return None
    return float(freqs[int(np.argmax(pgram))] * 60.0)


def ungated_hr(bvp: BvpSeries, cfg: GatingConfig | None = None) -> tuple[float | None, float | None]:
    cfg = cfg or GatingConfig()
    y = np.asarray(bvp.bvp_raw if len(bvp.bvp_raw) else bvp.bvp_filtered, dtype=float)
    if len(y) < int(cfg.fps * 2):
        return None, None
    yf = _bandpass(y, cfg.fps, cfg.bandpass_low_hz, cfg.bandpass_high_hz)
    return _welch_hr(yf, cfg.fps), _sqi(y, cfg.fps)


class GatedHRTracker:
    """Stateful gated HR over sliding windows (handles stale)."""

    def __init__(self, config: FusionConfig | GatingConfig | None = None):
        if isinstance(config, FusionConfig):
            self.cfg = config.gating
        else:
            self.cfg = config or GatingConfig()
        self._last_hr: float | None = None
        self._last_good_t: float | None = None

    def reset(self) -> None:
        self._last_hr = None
        self._last_good_t = None

    def estimate(
        self,
        bvp: BvpSeries,
        mask: IntervalSet,
        *,
        t_end: float | None = None,
        window_s: float | None = None,
    ) -> GatedHR:
        cfg = self.cfg
        win = float(window_s if window_s is not None else cfg.hr_window_s)
        if len(bvp) == 0:
            return GatedHR(None, None, 0.0, "none", stale=False)

        t = np.asarray(bvp.t, dtype=float)
        y = np.asarray(bvp.bvp_raw, dtype=float)
        if len(y) != len(t):
            y = np.asarray(bvp.bvp_filtered, dtype=float)
        te = float(t_end if t_end is not None else t[-1])
        t0 = te - win
        sel = (t >= t0) & (t < te)
        if sel.sum() < int(cfg.fps * 2):
            return GatedHR(None, None, 0.0, "none", stale=False, t_end=te)

        tw = t[sel]
        yw = y[sel]
        mask_bool = mask.mask_samples(tw)
        coverage = 1.0 - float(np.mean(mask_bool)) if len(mask_bool) else 1.0

        # Raw (ungated) on same window
        y_raw_f = _bandpass(yw, cfg.fps, cfg.bandpass_low_hz, cfg.bandpass_high_hz)
        hr_raw = _welch_hr(y_raw_f, cfg.fps)
        sqi_raw = _sqi(yw, cfg.fps)

        if coverage < cfg.min_coverage:
            stale = True
            hr = self._last_hr
            method: Method = "stale"
            if self._last_good_t is not None and (te - self._last_good_t) > cfg.stale_max_s:
                hr = None
                method = "none"
            return GatedHR(
                hr=hr,
                sqi=None,
                coverage=coverage,
                method=method,
                stale=stale,
                hr_raw=hr_raw,
                sqi_raw=sqi_raw,
                t_end=te,
            )

        longest = _longest_masked_gap(mask_bool, tw)
        clean = ~mask_bool
        if longest <= cfg.interp_max_gap_s and mask_bool.any():
            y_fill = _interpolate_masked(tw, yw, mask_bool)
            y_f = _bandpass(y_fill, cfg.fps, cfg.bandpass_low_hz, cfg.bandpass_high_hz)
            hr = _welch_hr(y_f, cfg.fps)
            method = "welch_interp"
            sqi = _weighted_clean_sqi(tw, yw, mask_bool, cfg.fps)
        elif not mask_bool.any():
            y_f = _bandpass(yw, cfg.fps, cfg.bandpass_low_hz, cfg.bandpass_high_hz)
            hr = _welch_hr(y_f, cfg.fps)
            method = "welch_interp"
            sqi = _sqi(yw, cfg.fps)
        else:
            hr = _lomb_hr(
                tw[clean],
                yw[clean],
                lo_hz=cfg.bandpass_low_hz,
                hi_hz=cfg.bandpass_high_hz,
            )
            method = "lombscargle"
            sqi = _weighted_clean_sqi(tw, yw, mask_bool, cfg.fps)

        if hr is not None:
            self._last_hr = hr
            self._last_good_t = te

        return GatedHR(
            hr=hr,
            sqi=sqi,
            coverage=coverage,
            method=method,
            stale=False,
            hr_raw=hr_raw,
            sqi_raw=sqi_raw,
            t_end=te,
        )


def _weighted_clean_sqi(t: np.ndarray, y: np.ndarray, mask_bool: np.ndarray, fps: float) -> float | None:
    """SQI on clean runs ≥ 3 s, length-weighted."""
    n = len(mask_bool)
    scores: list[tuple[float, float]] = []
    i = 0
    while i < n:
        if mask_bool[i]:
            i += 1
            continue
        j = i + 1
        while j < n and not mask_bool[j]:
            j += 1
        dur = float(t[j - 1] - t[i]) if j > i else 0.0
        if j < n:
            dur = float(t[j] - t[i])
        if dur >= 3.0 and (j - i) >= int(fps * 2):
            scores.append((_sqi(y[i:j], fps), dur))
        i = j
    if not scores:
        clean = y[~mask_bool]
        if len(clean) >= int(fps * 2):
            return _sqi(clean, fps)
        return None
    num = sum(s * d for s, d in scores)
    den = sum(d for _, d in scores)
    return float(num / den) if den > 0 else None


def gated_hr(
    bvp: BvpSeries,
    mask: IntervalSet,
    config: FusionConfig | GatingConfig | None = None,
    *,
    t_end: float | None = None,
    tracker: GatedHRTracker | None = None,
) -> GatedHR:
    tr = tracker or GatedHRTracker(config)
    return tr.estimate(bvp, mask, t_end=t_end)


def _physio_cfg(config: FusionConfig | PhysioFeaturesConfig | GatingConfig | None) -> PhysioFeaturesConfig:
    if isinstance(config, FusionConfig):
        return config.physio
    if isinstance(config, PhysioFeaturesConfig):
        return config
    return PhysioFeaturesConfig()


def _gating_cfg(config: FusionConfig | PhysioFeaturesConfig | GatingConfig | None) -> GatingConfig:
    if isinstance(config, FusionConfig):
        return config.gating
    if isinstance(config, GatingConfig):
        return config
    return GatingConfig()


def _extract_clean_ibis(
    bvp: BvpSeries,
    mask: IntervalSet,
    cfg: GatingConfig,
    *,
    t_end: float | None = None,
    window_s: float | None = None,
) -> tuple[np.ndarray, list[bool], np.ndarray, float, float]:
    """Return (ibi_s full, clean_flags, clean_ibi_s, coverage, t_end)."""
    empty = (np.asarray([], dtype=float), [], np.asarray([], dtype=float), 0.0, float(t_end or 0.0))
    if len(bvp) == 0:
        return empty

    t = np.asarray(bvp.t, dtype=float)
    y = np.asarray(bvp.bvp_filtered if len(bvp.bvp_filtered) else bvp.bvp_raw, dtype=float)
    te = float(t_end if t_end is not None else t[-1])
    win = float(window_s if window_s is not None else cfg.hrv_window_s)
    t0 = te - win
    sel = (t >= t0) & (t < te)
    if sel.sum() < int(cfg.fps * 5):
        return empty[0], empty[1], empty[2], 0.0, te

    tw = t[sel]
    yw = y[sel]
    if np.nanstd(yw) > 0:
        yw = _bandpass(yw, cfg.fps, cfg.bandpass_low_hz, cfg.bandpass_high_hz)
    coverage = 1.0 - float(np.mean(mask.mask_samples(tw)))

    peaks = _detect_peaks(yw, cfg.fps)
    if len(peaks) < 2:
        return np.asarray([], dtype=float), [], np.asarray([], dtype=float), coverage, te

    peak_t = tw[peaks]
    ibi = np.diff(peak_t)
    clean_ibi: list[float] = []
    clean_flags: list[bool] = []
    for i in range(len(ibi)):
        # Physiological IBI gate (~30–180 bpm)
        ib = float(ibi[i])
        phys_ok = 0.33 <= ib <= 2.0
        seg = IntervalSet([(float(peak_t[i]), float(peak_t[i + 1]))])
        ok = phys_ok and len(seg.intersect(mask)) == 0
        clean_flags.append(ok)
        if ok:
            clean_ibi.append(ib)
    return ibi.astype(float), clean_flags, np.asarray(clean_ibi, dtype=float), coverage, te


def _pnn50(
    clean_flags: list[bool],
    ibi_s: np.ndarray,
    *,
    threshold_ms: float = 50.0,
    min_pairs: int = 15,
) -> float | None:
    """pNN50 on originally-adjacent pairs where both IBIs are clean."""
    if len(ibi_s) < 2 or len(clean_flags) != len(ibi_s):
        return None
    diffs_ok = 0
    n_pairs = 0
    thr = threshold_ms / 1000.0
    for i in range(len(ibi_s) - 1):
        if clean_flags[i] and clean_flags[i + 1]:
            n_pairs += 1
            if abs(float(ibi_s[i + 1]) - float(ibi_s[i])) > thr:
                diffs_ok += 1
    if n_pairs < min_pairs:
        return None
    return float(diffs_ok / n_pairs)


def gated_hrv(
    bvp: BvpSeries,
    mask: IntervalSet,
    config: FusionConfig | GatingConfig | PhysioFeaturesConfig | None = None,
    *,
    t_end: float | None = None,
    window_s: float | None = None,
) -> GatedHRV:
    """HRV with reject-only IBIs (§6.5) — no interpolation."""
    cfg = _gating_cfg(config)
    physio = _physio_cfg(config)

    empty = GatedHRV(None, None, 0, None, 0.0, pnn50=None, t_end=t_end)
    ibi, clean_flags, clean_ibi, coverage, te = _extract_clean_ibis(
        bvp, mask, cfg, t_end=t_end, window_s=window_s
    )
    if len(bvp) == 0:
        return empty

    n_clean = int(len(clean_ibi))
    if len(ibi) == 0:
        return GatedHRV(None, None, 0, None, coverage, pnn50=None, t_end=te)
    if n_clean < cfg.hrv_min_ibi:
        return GatedHRV(
            None,
            None,
            n_clean,
            None,
            coverage,
            pnn50=None,
            t_end=te,
            clean_ibi_s=clean_ibi,
            clean_flags=clean_flags,
        )

    ibi_ms = clean_ibi * 1000.0
    sdnn = float(np.std(ibi_ms, ddof=1)) if n_clean >= 2 else None

    diffs = []
    for i in range(len(ibi) - 1):
        if clean_flags[i] and clean_flags[i + 1]:
            diffs.append((float(ibi[i + 1]) - float(ibi[i])) * 1000.0)
    rmssd = float(np.sqrt(np.mean(np.square(diffs)))) if diffs else None

    lf_hf = None
    if coverage >= cfg.hrv_lfhf_min_coverage and n_clean >= cfg.hrv_min_ibi:
        lf_hf = _lf_hf(clean_ibi)

    pnn50 = None
    if physio.enable_pnn50:
        pnn50 = _pnn50(
            clean_flags,
            ibi,
            threshold_ms=physio.pnn50_threshold_ms,
            min_pairs=physio.pnn50_min_pairs,
        )

    return GatedHRV(
        rmssd=rmssd,
        sdnn=sdnn,
        n_clean_ibi=n_clean,
        lf_hf=lf_hf,
        coverage=coverage,
        pnn50=pnn50,
        t_end=te,
        clean_ibi_s=clean_ibi,
        clean_flags=clean_flags,
    )


def _rsa_breathing_rate(
    clean_ibi_s: np.ndarray,
    physio: PhysioFeaturesConfig,
) -> tuple[float | None, float | None, list[str]]:
    """RSA Welch on clean IBI → (bpm, peak_hz, reasons)."""
    reasons: list[str] = []
    if len(clean_ibi_s) < physio.rr_min_ibi:
        return None, None, ["insufficient_ibi"]
    t = np.cumsum(clean_ibi_s)
    if t[-1] < 8.0:
        return None, None, ["insufficient_duration"]
    try:
        fs = float(physio.rr_resample_hz)
        sig = CubicSpline(t, clean_ibi_s)(np.arange(0, t[-1], 1.0 / fs))
        if len(sig) < 16:
            return None, None, ["insufficient_duration"]
        # Optional light bandpass in respiratory band
        lo, hi = physio.rr_band_low_hz, physio.rr_band_high_hz
        if len(sig) >= 24:
            try:
                sig = _bandpass(sig, fs, lo, hi)
            except Exception:
                pass
        nperseg = min(len(sig), max(32, int(fs * 16)))
        f, pxx = welch(sig, fs=fs, nperseg=nperseg)
        band = (f >= lo) & (f <= hi)
        if not np.any(band):
            return None, None, ["out_of_band"]
        fb, pb = f[band], pxx[band]
        peak_i = int(np.argmax(pb))
        peak_hz = float(fb[peak_i])
        band_power = float(np.sum(pb))
        peak_power = float(pb[peak_i])
        if band_power < 1e-18 or (peak_power / band_power) < physio.rr_min_peak_frac:
            return None, peak_hz, ["weak_spectral_peak"]
        bpm = 60.0 * peak_hz
        if not (physio.rr_min_bpm <= bpm <= physio.rr_max_bpm):
            return None, peak_hz, ["out_of_band"]
        return float(bpm), peak_hz, reasons
    except Exception:
        return None, None, ["rsa_failed"]


def _heartpy_breathing_rate(
    bvp: BvpSeries,
    mask: IntervalSet,
    cfg: GatingConfig,
    physio: PhysioFeaturesConfig,
    *,
    t_end: float,
    window_s: float,
) -> tuple[float | None, list[str]]:
    try:
        import heartpy as hp
    except Exception:
        return None, ["heartpy_unavailable"]

    t = np.asarray(bvp.t, dtype=float)
    y = np.asarray(bvp.bvp_filtered if len(bvp.bvp_filtered) else bvp.bvp_raw, dtype=float)
    t0 = t_end - window_s
    sel = (t >= t0) & (t < t_end)
    if sel.sum() < int(cfg.fps * 10):
        return None, ["insufficient_samples"]
    tw, yw = t[sel], y[sel].astype(float)
    coverage = 1.0 - float(np.mean(mask.mask_samples(tw)))
    if coverage < physio.rr_min_coverage:
        return None, ["low_coverage"]
    # Short-gap interpolate masked samples for heartpy only
    m = mask.mask_samples(tw)
    if np.any(m):
        good = ~m
        if good.sum() < 10:
            return None, ["low_coverage"]
        yw = yw.copy()
        yw[m] = np.interp(tw[m], tw[good], yw[good])
    try:
        _wd, measures = hp.process(yw, sample_rate=cfg.fps, high_precision=True, clean_rr=True)
        br = measures.get("breathingrate")
        if br is None or not np.isfinite(float(br)):
            return None, ["heartpy_no_br"]
        br_f = float(br)
        # heartpy breathingrate is typically Hz
        bpm = br_f * 60.0 if br_f < 2.0 else br_f
        if not (physio.rr_min_bpm <= bpm <= physio.rr_max_bpm):
            return None, ["out_of_band"]
        return bpm, []
    except Exception:
        return None, ["heartpy_failed"]


def _bvp_welch_breathing_rate(
    bvp: BvpSeries,
    mask: IntervalSet,
    cfg: GatingConfig,
    physio: PhysioFeaturesConfig,
    *,
    t_end: float,
    window_s: float,
) -> tuple[float | None, float | None, list[str]]:
    t = np.asarray(bvp.t, dtype=float)
    y = np.asarray(bvp.bvp_raw if len(bvp.bvp_raw) else bvp.bvp_filtered, dtype=float)
    t0 = t_end - window_s
    sel = (t >= t0) & (t < t_end)
    if sel.sum() < int(cfg.fps * 10):
        return None, None, ["insufficient_samples"]
    tw, yw = t[sel], y[sel].astype(float)
    coverage = 1.0 - float(np.mean(mask.mask_samples(tw)))
    if coverage < physio.rr_min_coverage:
        return None, None, ["low_coverage"]
    m = mask.mask_samples(tw)
    if np.any(m):
        good = ~m
        if good.sum() < 10:
            return None, None, ["low_coverage"]
        yw = yw.copy()
        yw[m] = np.interp(tw[m], tw[good], yw[good])
    lo, hi = physio.rr_band_low_hz, physio.rr_band_high_hz
    try:
        yw = _bandpass(yw, cfg.fps, lo, hi)
        f, pxx = welch(yw, cfg.fps, nperseg=min(len(yw), max(64, int(cfg.fps * 8))))
        band = (f >= lo) & (f <= hi)
        if not np.any(band):
            return None, None, ["out_of_band"]
        fb, pb = f[band], pxx[band]
        peak_i = int(np.argmax(pb))
        peak_hz = float(fb[peak_i])
        band_power = float(np.sum(pb))
        if band_power < 1e-18 or (float(pb[peak_i]) / band_power) < physio.rr_min_peak_frac:
            return None, peak_hz, ["weak_spectral_peak"]
        bpm = 60.0 * peak_hz
        if not (physio.rr_min_bpm <= bpm <= physio.rr_max_bpm):
            return None, peak_hz, ["out_of_band"]
        return float(bpm), peak_hz, []
    except Exception:
        return None, None, ["bvp_welch_failed"]


def gated_respiration(
    bvp: BvpSeries,
    mask: IntervalSet,
    config: FusionConfig | PhysioFeaturesConfig | GatingConfig | None = None,
    *,
    t_end: float | None = None,
    window_s: float | None = None,
    clean_ibi_s: np.ndarray | None = None,
    speech_ratio: float | None = None,
    motion_ratio: float | None = None,
) -> GatedRespiration:
    """Estimate breathing rate from gated BVP / clean IBI (R1)."""
    cfg = _gating_cfg(config)
    physio = _physio_cfg(config)
    reasons: list[str] = []

    if not physio.enable_respiration:
        return GatedRespiration(None, "none", 0.0, 0, reasons=["disabled"], t_end=t_end)

    win = float(window_s if window_s is not None else physio.rr_window_s)
    if clean_ibi_s is None:
        _ibi, _flags, clean_ibi_s, coverage, te = _extract_clean_ibis(
            bvp, mask, cfg, t_end=t_end, window_s=win
        )
    else:
        clean_ibi_s = np.asarray(clean_ibi_s, dtype=float)
        te = float(t_end if t_end is not None else (float(bvp.t[-1]) if len(bvp) else 0.0))
        t = np.asarray(bvp.t, dtype=float) if len(bvp) else np.asarray([])
        if len(t):
            sel = (t >= te - win) & (t < te)
            tw = t[sel]
            coverage = 1.0 - float(np.mean(mask.mask_samples(tw))) if len(tw) else 0.0
        else:
            coverage = 0.0

    n_clean = int(len(clean_ibi_s))

    if speech_ratio is not None and speech_ratio > physio.rr_max_speech_ratio:
        reasons.append("speech_ratio")
    if motion_ratio is not None and motion_ratio > physio.rr_max_motion_ratio:
        reasons.append("motion_ratio")
    if coverage < physio.rr_min_coverage:
        reasons.append("low_coverage")
    if n_clean < physio.rr_min_ibi:
        reasons.append("insufficient_ibi")

    if reasons:
        return GatedRespiration(
            None, "none", coverage, n_clean, reasons=reasons, t_end=te
        )

    method_pref = physio.rr_method
    bpm: float | None = None
    peak_hz: float | None = None
    method: RRMethod = "none"
    path_reasons: list[str] = []

    def try_rsa() -> bool:
        nonlocal bpm, peak_hz, method, path_reasons
        bpm, peak_hz, path_reasons = _rsa_breathing_rate(clean_ibi_s, physio)
        if bpm is not None:
            method = "rsa_welch"
            return True
        return False

    def try_heartpy() -> bool:
        nonlocal bpm, method, path_reasons
        bpm, path_reasons = _heartpy_breathing_rate(
            bvp, mask, cfg, physio, t_end=te, window_s=win
        )
        if bpm is not None:
            method = "heartpy"
            return True
        return False

    def try_bvp() -> bool:
        nonlocal bpm, peak_hz, method, path_reasons
        bpm, peak_hz, path_reasons = _bvp_welch_breathing_rate(
            bvp, mask, cfg, physio, t_end=te, window_s=win
        )
        if bpm is not None:
            method = "bvp_welch"
            return True
        return False

    if method_pref == "rsa_welch":
        try_rsa()
    elif method_pref == "heartpy":
        try_heartpy()
    elif method_pref == "bvp_welch":
        try_bvp()
    elif method_pref == "auto":
        if not try_rsa():
            if "weak_spectral_peak" in path_reasons:
                try_heartpy()
            if bpm is None and physio.rr_allow_bvp_fallback:
                try_bvp()
    else:
        path_reasons = ["unknown_method"]

    if bpm is None:
        reasons.extend(path_reasons or ["rr_failed"])
        return GatedRespiration(None, "none", coverage, n_clean, reasons=reasons, peak_hz=peak_hz, t_end=te)

    return GatedRespiration(
        breathing_rate_bpm=bpm,
        method=method,
        coverage=coverage,
        n_clean_ibi=n_clean,
        reasons=[],
        peak_hz=peak_hz,
        t_end=te,
    )


def _detect_peaks(y: np.ndarray, fps: float) -> np.ndarray:
    try:
        import heartpy as hp

        wd, _ = hp.process(y, sample_rate=fps, high_precision=True, clean_rr=True)
        peaklist = wd.get("peaklist")
        if peaklist is not None and len(peaklist):
            masklist = wd.get("ybeat")
            # heartpy peaklist are indices
            peaks = np.asarray(peaklist, dtype=int)
            peaks = peaks[(peaks >= 0) & (peaks < len(y))]
            return peaks
    except Exception:
        pass
    # Fallback local maxima
    refractory = max(1, int(0.35 * fps))
    thr = float(np.mean(y) + 0.15 * np.std(y))
    peaks: list[int] = []
    i = 1
    while i < len(y) - 1:
        if y[i] >= thr and y[i] >= y[i - 1] and y[i] >= y[i + 1]:
            if not peaks or i - peaks[-1] >= refractory:
                peaks.append(i)
                i += refractory
                continue
        i += 1
    return np.asarray(peaks, dtype=int)


def _lf_hf(ibi_s: np.ndarray) -> float | None:
    if len(ibi_s) < 8:
        return None
    t = np.cumsum(ibi_s)
    try:
        from scipy.interpolate import CubicSpline

        fs = 4.0
        sig = CubicSpline(t, ibi_s)(np.arange(0, t[-1], 1 / fs))
        f, pxx = welch(sig, fs=fs, nperseg=min(len(sig), 256))
        lf = float(pxx[(f >= 0.04) & (f < 0.15)].sum())
        hf = float(pxx[(f >= 0.15) & (f < 0.4)].sum())
        if hf < 1e-12:
            return None
        return lf / hf
    except Exception:
        return None


def gated_hr_to_dict(g: GatedHR) -> dict[str, Any]:
    return {
        "hr": g.hr,
        "sqi": g.sqi,
        "coverage": g.coverage,
        "method": g.method,
        "stale": g.stale,
        "hr_raw": g.hr_raw,
        "sqi_raw": g.sqi_raw,
        "t_end": g.t_end,
    }
