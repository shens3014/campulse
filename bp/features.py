"""BVP → feature vector for personal BP regression."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

FEATURE_NAMES = [
    "hr_fft",
    "sqi",
    "hr_bpm",
    "ibi_ms",
    "sdnn",
    "rmssd",
    "pnn50",
    "lf_hf",
    "breathingrate",
    "bvp_std",
    "bvp_range",
    "bvp_skew",
    "bvp_kurtosis",
    "peak_count",
    "peak_amp_mean",
    "peak_amp_std",
    "rise_time_mean",
    "pulse_width_mean",
]

# v2 adds artifact_ratio; gated HRV / peaks when mask is provided (§6.6)
FEATURE_NAMES_V2 = FEATURE_NAMES + ["artifact_ratio"]
FEATURES_SCHEMA_V2 = "bp_features_v2"


def _safe_float(value: Any, default: float = float("nan")) -> float:
    if value is None:
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(out):
        return default
    return out


def _skew_kurtosis(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if x.size < 3:
        return float("nan"), float("nan")
    m = float(np.mean(x))
    s = float(np.std(x))
    if s < 1e-12:
        return 0.0, 0.0
    z = (x - m) / s
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4) - 3.0)
    return skew, kurt


def _find_peaks(bvp: np.ndarray, fps: float) -> list[int]:
    refractory = max(1, int(0.35 * fps))
    thr = float(np.mean(bvp) + 0.15 * np.std(bvp))
    peaks: list[int] = []
    i = 1
    while i < len(bvp) - 1:
        if bvp[i] >= thr and bvp[i] >= bvp[i - 1] and bvp[i] >= bvp[i + 1]:
            if not peaks or i - peaks[-1] >= refractory:
                peaks.append(i)
                i += refractory
                continue
        i += 1
    return peaks


def _peak_features(
    bvp: np.ndarray,
    fps: float,
    *,
    ts: np.ndarray | None = None,
    mask_bool: np.ndarray | None = None,
) -> dict[str, float]:
    bvp = np.asarray(bvp, dtype=float)
    empty = {
        "peak_count": float("nan"),
        "peak_amp_mean": float("nan"),
        "peak_amp_std": float("nan"),
        "rise_time_mean": float("nan"),
        "pulse_width_mean": float("nan"),
    }
    if bvp.size < int(fps * 2) or fps <= 0:
        return empty

    refractory = max(1, int(0.35 * fps))
    peaks = _find_peaks(bvp, fps)
    if len(peaks) < 2:
        return empty

    # Keep peaks whose pulse interval does not intersect mask
    if mask_bool is not None and ts is not None and len(ts) == len(bvp):
        kept: list[int] = []
        for p in peaks:
            # Reject peak if sample itself masked or neighbors to previous peak masked
            if mask_bool[p]:
                continue
            kept.append(p)
        # Also drop IBIs that intersect mask
        clean_peaks: list[int] = []
        for i, p in enumerate(kept):
            if i == 0:
                clean_peaks.append(p)
                continue
            prev = kept[i - 1]
            if np.any(mask_bool[prev : p + 1]):
                continue
            clean_peaks.append(p)
        peaks = clean_peaks

    if len(peaks) < 2:
        return empty

    amps = bvp[peaks]
    rise_times = []
    widths = []
    for p in peaks:
        left = max(0, p - refractory)
        trough = left + int(np.argmin(bvp[left:p])) if p > left else p
        rise_times.append((p - trough) / fps)
        half = float(bvp[trough] + 0.5 * (bvp[p] - bvp[trough]))
        l = p
        while l > trough and bvp[l] > half:
            l -= 1
        r = p
        while r < min(len(bvp) - 1, p + refractory) and bvp[r] > half:
            r += 1
        widths.append((r - l) / fps)

    return {
        "peak_count": float(len(peaks)),
        "peak_amp_mean": float(np.mean(amps)),
        "peak_amp_std": float(np.std(amps)),
        "rise_time_mean": float(np.mean(rise_times)) if rise_times else float("nan"),
        "pulse_width_mean": float(np.mean(widths)) if widths else float("nan"),
    }


def _mask_array(ts: np.ndarray, mask) -> np.ndarray | None:
    if mask is None:
        return None
    # duck-type IntervalSet
    if hasattr(mask, "mask_samples"):
        return np.asarray(mask.mask_samples(ts), dtype=bool)
    arr = np.asarray(mask, dtype=bool)
    if arr.shape != ts.shape:
        raise ValueError("mask bool array must match ts length")
    return arr


def extract_features_from_bvp(
    bvp,
    ts=None,
    *,
    fps: float | None = None,
    hr: float | None = None,
    sqi: float | None = None,
    hrv: dict | None = None,
    mask=None,
    version: str = "v1",
) -> dict[str, float]:
    """Build a flat feature dict from a BVP waveform (+ optional FacePhys metrics).

    When ``mask`` is an IntervalSet (or bool array), distribution / peak / HRV-like
    stats use only clean samples (bp_features_v2).
    """
    bvp = np.asarray(bvp, dtype=float).ravel()
    hrv = hrv or {}

    if ts is not None:
        ts_arr = np.asarray(ts, dtype=float).ravel()
        if len(ts_arr) != len(bvp):
            ts_arr = np.arange(len(bvp), dtype=float) / float(fps or 30.0)
    else:
        ts_arr = np.arange(len(bvp), dtype=float) / float(fps or 30.0)

    if fps is None:
        if len(ts_arr) >= 2:
            dt = np.diff(ts_arr)
            dt = dt[dt > 0]
            fps = float(1.0 / np.median(dt)) if len(dt) else 30.0
        else:
            fps = 30.0

    mask_bool = _mask_array(ts_arr, mask)
    artifact_ratio = float(np.mean(mask_bool)) if mask_bool is not None and len(mask_bool) else 0.0

    if mask_bool is not None and mask_bool.any():
        clean = bvp[~mask_bool]
    else:
        clean = bvp

    skew, kurt = _skew_kurtosis(clean)
    peaks = _peak_features(bvp, float(fps), ts=ts_arr, mask_bool=mask_bool)

    # Optional gated HRV override when mask present
    sdnn = _safe_float(hrv.get("sdnn"))
    rmssd = _safe_float(hrv.get("rmssd"))
    pnn50 = _safe_float(hrv.get("pnn50"))
    lf_hf = _safe_float(hrv.get("LF/HF"))
    ibi_ms = _safe_float(hrv.get("ibi"))
    hr_bpm = _safe_float(hrv.get("bpm"))

    if mask_bool is not None:
        try:
            from fusion.gated_hr import gated_hr, gated_hrv
            from fusion.intervals import IntervalSet
            from fusion.types import BvpSeries

            if hasattr(mask, "mask_samples"):
                mset = mask
            else:
                # Build intervals from bool runs
                from fusion.artifacts import _run_lengths

                mset = IntervalSet(_run_lengths(mask_bool, ts_arr))
            series = BvpSeries(t=ts_arr, bvp_raw=bvp, bvp_filtered=bvp)
            ghr = gated_hr(series, mset)
            ghrv = gated_hrv(series, mset)
            if ghr.hr is not None:
                hr = ghr.hr
            if ghr.sqi is not None:
                sqi = ghr.sqi
            if ghrv.sdnn is not None:
                sdnn = ghrv.sdnn
            if ghrv.rmssd is not None:
                rmssd = ghrv.rmssd
            if ghrv.lf_hf is not None:
                lf_hf = ghrv.lf_hf
            if ghrv.pnn50 is not None:
                pnn50 = ghrv.pnn50
            if ghrv.n_clean_ibi > 0:
                # Approximate mean IBI from clean count / duration
                dur = float(ts_arr[-1] - ts_arr[0]) if len(ts_arr) > 1 else float("nan")
                if np.isfinite(dur) and dur > 0 and ghrv.n_clean_ibi > 0:
                    ibi_ms = 1000.0 * dur / max(ghrv.n_clean_ibi, 1)
                hr_bpm = 60000.0 / ibi_ms if ibi_ms and ibi_ms > 0 else hr_bpm
            try:
                from fusion.gated_hr import gated_respiration

                grr = gated_respiration(
                    series,
                    mset,
                    clean_ibi_s=ghrv.clean_ibi_s,
                )
                if grr.breathing_rate_bpm is not None:
                    # bp historical column matches heartpy: Hz
                    hrv = dict(hrv)
                    hrv["breathingrate"] = float(grr.breathing_rate_bpm) / 60.0
            except Exception:
                pass
        except Exception:
            pass

    feats = {
        "hr_fft": _safe_float(hr),
        "sqi": _safe_float(sqi),
        "hr_bpm": hr_bpm,
        "ibi_ms": ibi_ms,
        "sdnn": sdnn,
        "rmssd": rmssd,
        "pnn50": pnn50,
        "lf_hf": lf_hf,
        "breathingrate": _safe_float(hrv.get("breathingrate")),
        "bvp_std": float(np.std(clean)) if clean.size else float("nan"),
        "bvp_range": float(np.ptp(clean)) if clean.size else float("nan"),
        "bvp_skew": skew,
        "bvp_kurtosis": kurt,
        **peaks,
        "artifact_ratio": artifact_ratio,
    }

    names = FEATURE_NAMES_V2 if version in ("v2", "bp_features_v2") or mask is not None else FEATURE_NAMES
    return {name: _safe_float(feats.get(name)) for name in names}


def features_to_vector(feats: dict[str, float], *, version: str = "v1") -> np.ndarray:
    names = FEATURE_NAMES_V2 if version in ("v2", "bp_features_v2") else FEATURE_NAMES
    return np.array([_safe_float(feats.get(name)) for name in names], dtype=float)


def extract_features_from_session(
    session_dir: Path | str,
    *,
    mask=None,
    version: str = "v1",
) -> dict[str, float]:
    """Load rppg_summary.json / bvp.csv from a collected session and extract features."""
    session_dir = Path(session_dir)
    summary_path = session_dir / "rppg_summary.json"
    bvp_path = session_dir / "bvp.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing {summary_path}")

    summary = json.loads(summary_path.read_text())
    bvp = []
    ts = []
    if bvp_path.is_file():
        import csv

        with bvp_path.open(newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    bvp.append(float(row.get("bvp") or row.get("bvp_raw")))
                except (KeyError, ValueError, TypeError):
                    continue
                t = row.get("timestamp", row.get("t", ""))
                try:
                    ts.append(float(t) if t != "" else len(ts) / 30.0)
                except ValueError:
                    ts.append(len(ts) / 30.0)

    return extract_features_from_bvp(
        bvp,
        ts,
        hr=summary.get("hr"),
        sqi=summary.get("SQI", summary.get("sqi")),
        hrv=summary.get("hrv") or {},
        mask=mask,
        version=version,
    )


def write_features_json(session_dir: Path | str, feats: dict[str, float], *, name: str = "features.json") -> Path:
    session_dir = Path(session_dir)
    out = session_dir / name
    out.write_text(json.dumps(feats, indent=2))
    return out
