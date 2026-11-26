"""Gaussian heatmap and scanpath overlays (§10.5)."""

from __future__ import annotations

import math

import numpy as np

from apps.aoi.fixations import Fixation
from apps.aoi.grid import AOIRect


def _gaussian_kernel(sigma: float) -> np.ndarray:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    ax = np.arange(-radius, radius + 1, dtype=float)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    s = kernel.sum()
    if s > 0:
        kernel /= s
    return kernel.astype(np.float32)


def accumulation_map(
    fixations: list[Fixation],
    shape_hw: tuple[int, int],
    *,
    sigma_px: float,
) -> np.ndarray:
    h, w = shape_hw
    acc = np.zeros((h, w), dtype=np.float32)
    if not fixations or sigma_px <= 0:
        return acc
    kernel = _gaussian_kernel(sigma_px)
    kh, kw = kernel.shape
    cy, cx = kh // 2, kw // 2
    for fix in fixations:
        x = int(round(fix.x))
        y = int(round(fix.y))
        weight = max(fix.duration_s, 1e-3)
        y0, y1 = y - cy, y + (kh - cy)
        x0, x1 = x - cx, x + (kw - cx)
        iy0, iy1 = max(0, y0), min(h, y1)
        ix0, ix1 = max(0, x0), min(w, x1)
        ky0, ky1 = iy0 - y0, iy0 - y0 + (iy1 - iy0)
        kx0, kx1 = ix0 - x0, ix0 - x0 + (ix1 - ix0)
        if iy1 > iy0 and ix1 > ix0:
            acc[iy0:iy1, ix0:ix1] += kernel[ky0:ky1, kx0:kx1] * weight
    return acc


def render_heatmap(
    image_bgr: np.ndarray,
    fixations: list[Fixation],
    *,
    sigma_px: float,
    alpha: float = 0.5,
) -> np.ndarray:
    """Overlay jet heatmap on BGR image (alpha blend)."""
    import cv2

    acc = accumulation_map(fixations, image_bgr.shape[:2], sigma_px=sigma_px)
    if acc.max() <= 0:
        return image_bgr.copy()
    norm = (acc / acc.max() * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    out = image_bgr.astype(np.float32) * (1.0 - alpha) + colored.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def render_scanpath(
    image_bgr: np.ndarray,
    fixations: list[Fixation],
    *,
    aois: list[AOIRect] | None = None,
    max_radius: int = 40,
) -> np.ndarray:
    """Numbered fixation path; circle radius ∝ duration."""
    import cv2

    out = image_bgr.copy()
    if aois:
        for a in aois:
            cv2.rectangle(
                out,
                (int(a.x0), int(a.y0)),
                (int(a.x1), int(a.y1)),
                (80, 80, 80),
                1,
            )
    if not fixations:
        return out
    max_dur = max(f.duration_s for f in fixations) or 1.0
    pts = []
    for i, fix in enumerate(fixations):
        r = max(4, int(round(max_radius * (fix.duration_s / max_dur))))
        x, y = int(round(fix.x)), int(round(fix.y))
        pts.append((x, y))
        cv2.circle(out, (x, y), r, (0, 220, 255), 2)
        cv2.putText(
            out,
            str(i + 1),
            (x + 4, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    for a, b in zip(pts, pts[1:]):
        cv2.line(out, a, b, (200, 200, 200), 1, cv2.LINE_AA)
    return out
