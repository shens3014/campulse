"""Head / face / mouth motion series derived from eye frames (§6.3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from eye.types import FrameEyeState
from fusion.config import FusionConfig, GatingConfig
from fusion.types import EyeSeries


@dataclass
class MotionSeries:
    t: np.ndarray
    omega_deg_s: np.ndarray
    face_speed_canthal_s: np.ndarray
    mar: np.ndarray
    mar_std_1s: np.ndarray
    face_roi_luma: np.ndarray
    iris_speed: np.ndarray
    valid: np.ndarray
    event_label: list[str]

    def __len__(self) -> int:
        return int(len(self.t))


def _median_filter_1d(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) == 0:
        return x.copy()
    k = int(k) | 1  # odd
    pad = k // 2
    xp = np.pad(x.astype(float), (pad, pad), mode="edge")
    out = np.empty_like(x, dtype=float)
    for i in range(len(x)):
        out[i] = float(np.median(xp[i : i + k]))
    return out


def compute_motion(
    frames: list[FrameEyeState] | EyeSeries,
    config: FusionConfig | GatingConfig | None = None,
) -> MotionSeries:
    if isinstance(config, FusionConfig):
        cfg = config.gating
    else:
        cfg = config or GatingConfig()

    if isinstance(frames, EyeSeries):
        seq = frames.frames
        extras = frames.extras
    else:
        seq = frames
        extras = [getattr(f, "extras", None) for f in seq]

    n = len(seq)
    t = np.array([f.t for f in seq], dtype=float)
    yaw = np.array([f.pose.yaw if f.pose.ok else np.nan for f in seq], dtype=float)
    pitch = np.array([f.pose.pitch if f.pose.ok else np.nan for f in seq], dtype=float)
    roll = np.array([f.pose.roll if f.pose.ok else np.nan for f in seq], dtype=float)
    valid = np.array([f.quality.valid for f in seq], dtype=bool)

    # Fill pose NaNs with previous for filtering
    for arr in (yaw, pitch, roll):
        last = 0.0
        for i in range(n):
            if np.isfinite(arr[i]):
                last = arr[i]
            else:
                arr[i] = last

    k = max(1, int(cfg.pose_median_frames))
    yaw_f = _median_filter_1d(yaw, k)
    pitch_f = _median_filter_1d(pitch, k)
    roll_f = _median_filter_1d(roll, k)

    omega = np.zeros(n, dtype=float)
    for i in range(1, n - 1):
        dt = t[i + 1] - t[i - 1]
        if dt <= 1e-6:
            continue
        dy = yaw_f[i + 1] - yaw_f[i - 1]
        dp = pitch_f[i + 1] - pitch_f[i - 1]
        dr = roll_f[i + 1] - roll_f[i - 1]
        omega[i] = float(np.sqrt(dy * dy + dp * dp + dr * dr) / dt)
    if n >= 2:
        omega[0] = omega[1]
        omega[-1] = omega[-2]

    # Face center speed in canthal units / s
    face_xy = np.full((n, 2), np.nan)
    canthal = np.full(n, np.nan)
    mar = np.full(n, np.nan)
    luma = np.full(n, np.nan)
    iris = np.full((n, 2), np.nan)
    labels: list[str] = []

    for i, (f, ex) in enumerate(zip(seq, extras)):
        labels.append(f.event.label if f.event else "unknown")
        if ex is not None and ex.face_center_norm is not None:
            face_xy[i] = ex.face_center_norm
        if ex is not None and ex.canthal_px is not None:
            canthal[i] = ex.canthal_px
        if ex is not None and ex.mar is not None:
            mar[i] = ex.mar
        if ex is not None and ex.face_roi_luma is not None:
            luma[i] = ex.face_roi_luma
        elif f.quality.face_roi_luma is not None:
            luma[i] = f.quality.face_roi_luma
        if f.gaze.iris_rel is not None:
            iris[i] = f.gaze.iris_rel

    # Forward-fill canthal for normalization
    last_c = np.nanmedian(canthal) if np.any(np.isfinite(canthal)) else 100.0
    if not np.isfinite(last_c) or last_c < 1:
        last_c = 100.0
    canthal_filled = canthal.copy()
    for i in range(n):
        if np.isfinite(canthal_filled[i]) and canthal_filled[i] > 1:
            last_c = canthal_filled[i]
        else:
            canthal_filled[i] = last_c

    face_speed = np.zeros(n, dtype=float)
    for i in range(1, n):
        dt = t[i] - t[i - 1]
        if dt <= 1e-6 or not np.all(np.isfinite(face_xy[i])) or not np.all(np.isfinite(face_xy[i - 1])):
            continue
        # face_center_norm is in image fractions; convert approx to px via canthal scale:
        # use delta in norm * typical image width proxy: canthal ≈ known px of ~9cm span.
        # Speed in "canthal units / s" ≈ ||Δnorm|| * (image_diag_proxy) / canthal / dt
        # Simpler: treat canthal_px as length unit in image; assume image width ≈ 4*canthal
        # so Δnorm * 4 * canthal / canthal = 4 * ||Δnorm|| canthal-units
        d = float(np.hypot(face_xy[i, 0] - face_xy[i - 1, 0], face_xy[i, 1] - face_xy[i - 1, 1]))
        # Convert normalized delta to canthal units: image width ~ w, canthal_px known;
        # without w, use: speed_canthal = (d * ref_canthal_span_in_norm) — design says
        # "0.5 个眼角距 / s". Approximate: 1 canthal ≈ canthal_px/w of image width.
        # With only norm coords: Δnorm_x * (w/canthal) = Δ in canthal units.
        # Unknown w: use canthal_px as if image width were recorded via extras — fallback
        # assume canthal spans ~0.15 of image width → w/canthal ≈ 1/0.15 ≈ 6.7
        canthal_frac = 0.15
        face_speed[i] = (d / canthal_frac) / dt

    iris_speed = np.zeros(n, dtype=float)
    for i in range(1, n):
        dt = t[i] - t[i - 1]
        if dt <= 1e-6 or not np.all(np.isfinite(iris[i])) or not np.all(np.isfinite(iris[i - 1])):
            continue
        iris_speed[i] = float(np.hypot(iris[i, 0] - iris[i - 1, 0], iris[i, 1] - iris[i - 1, 1]) / dt)

    # Rolling std of MAR over mar_window_s
    mar_std = np.zeros(n, dtype=float)
    win = float(cfg.mar_window_s)
    j0 = 0
    for i in range(n):
        while j0 < i and t[i] - t[j0] > win:
            j0 += 1
        seg = mar[j0 : i + 1]
        seg = seg[np.isfinite(seg)]
        mar_std[i] = float(np.std(seg)) if len(seg) >= 3 else 0.0

    return MotionSeries(
        t=t,
        omega_deg_s=omega,
        face_speed_canthal_s=face_speed,
        mar=mar,
        mar_std_1s=mar_std,
        face_roi_luma=luma,
        iris_speed=iris_speed,
        valid=valid,
        event_label=labels,
    )
