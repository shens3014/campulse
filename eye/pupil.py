"""Experimental RGB pupil-to-iris ratio estimation."""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from eye.config import EyeConfig
from eye.landmarks import IRIS_CENTER_L, IRIS_CENTER_R, iris_radius_px
from eye.types import PupilState


def _estimate_one(
    frame_rgb: np.ndarray,
    points: np.ndarray,
    which: str,
    config: EyeConfig,
) -> float | None:
    center_idx = IRIS_CENTER_R if which == "R" else IRIS_CENTER_L
    if points.shape[0] <= center_idx:
        return None
    cx, cy = points[center_idx, :2]
    r = iris_radius_px(points, which)
    if r < 3:
        return None
    h, w = frame_rgb.shape[:2]
    rad = config.pupil_roi_scale * r
    x0 = int(max(0, cx - rad))
    y0 = int(max(0, cy - rad))
    x1 = int(min(w, cx + rad))
    y1 = int(min(h, cy + rad))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None

    roi = frame_rgb[y0:y1, x0:x1]
    red = roi[:, :, 0]
    size = config.pupil_roi_size
    red_r = cv2.resize(red, (size, size), interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enh = clahe.apply(red_r.astype(np.uint8))

    thr = float(np.percentile(enh, 20))
    mask = (enh <= thr).astype(np.uint8) * 255
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_labels <= 1:
        return None

    iris_area = math.pi * (0.5 * size / config.pupil_roi_scale) ** 2
    best = None
    best_area = 0
    for lab in range(1, n_labels):
        area = int(stats[lab, cv2.CC_STAT_AREA])
        frac = area / max(iris_area, 1.0)
        if config.pupil_area_min_frac <= frac <= config.pupil_area_max_frac and area > best_area:
            best_area = area
            best = lab
    if best is None:
        return None

    ys, xs = np.where(labels == best)
    if len(xs) < 5:
        return None
    pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    ellipse = cv2.fitEllipse(pts)
    (_, _), (ma, MA), _ = ellipse
    major = max(ma, MA)
    minor = min(ma, MA)
    if minor < 1e-3 or major / minor > config.pupil_axis_ratio_max:
        return None

    scale_back = (2.0 * rad) / size
    pupil_diam = major * scale_back
    iris_diam = 2.0 * r
    if iris_diam < 1e-3:
        return None
    return float(pupil_diam / iris_diam)


class PupilEstimator:
    def __init__(self, config: EyeConfig | None = None):
        self.config = config or EyeConfig()
        self._hist_l: deque[tuple[float, float]] = deque()
        self._hist_r: deque[tuple[float, float]] = deque()
        self._session_ratios: list[float] = []

    def reset(self) -> None:
        self._hist_l.clear()
        self._hist_r.clear()
        self._session_ratios.clear()

    def _smooth(
        self, hist: deque[tuple[float, float]], t: float, value: float | None
    ) -> float | None:
        if value is not None and np.isfinite(value):
            hist.append((t, value))
        while hist and t - hist[0][0] > self.config.pupil_median_window_s:
            hist.popleft()
        if not hist:
            return None
        return float(np.median([v for _, v in hist]))

    def update(
        self,
        *,
        t: float,
        frame_rgb: np.ndarray,
        points: np.ndarray,
        valid: bool,
        glare: bool,
        ipd: float,
        eyes_closed: bool,
    ) -> PupilState:
        cfg = self.config
        if (
            not valid
            or glare
            or eyes_closed
            or ipd < cfg.min_ipd_px_pupil
            or points.shape[0] == 0
        ):
            return PupilState(ok=False)

        raw_l = _estimate_one(frame_rgb, points, "L", cfg)
        raw_r = _estimate_one(frame_rgb, points, "R", cfg)
        ratio_l = self._smooth(self._hist_l, t, raw_l)
        ratio_r = self._smooth(self._hist_r, t, raw_r)
        ok = ratio_l is not None or ratio_r is not None
        for r in (ratio_l, ratio_r):
            if r is not None:
                self._session_ratios.append(r)
        return PupilState(ratio_l=ratio_l, ratio_r=ratio_r, ok=ok)

    def session_median(self) -> float | None:
        if not self._session_ratios:
            return None
        return float(np.median(self._session_ratios))
