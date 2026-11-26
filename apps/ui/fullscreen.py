"""Fullscreen OpenCV stimulus helpers + one-point gaze recenter (§5.4)."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np


def screen_size(cv2) -> tuple[int, int]:
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return int(w), int(h)
    except Exception:
        return 1440, 900


def open_fullscreen(cv2, name: str = "stim") -> str:
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    return name


def letterbox(
    image_bgr: np.ndarray, sw: int, sh: int, *, fill: tuple[int, int, int] = (0, 0, 0)
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit image into (sw,sh) preserving aspect; return canvas + mapping meta."""
    ih, iw = image_bgr.shape[:2]
    scale = min(sw / iw, sh / ih)
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    import cv2

    resized = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((sh, sw, 3), dtype=np.uint8)
    canvas[:] = fill
    x0 = (sw - nw) // 2
    y0 = (sh - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    meta = {
        "scale": float(scale),
        "x0": float(x0),
        "y0": float(y0),
        "nw": float(nw),
        "nh": float(nh),
        "iw": float(iw),
        "ih": float(ih),
        "sw": float(sw),
        "sh": float(sh),
    }
    return canvas, meta


def screen_norm_to_image_px(
    nx: float, ny: float, meta: dict[str, float]
) -> tuple[float, float] | None:
    """Map normalized screen coords [0,1] to image pixel coords; None if in letterbox."""
    sx = nx * meta["sw"]
    sy = ny * meta["sh"]
    x0, y0, nw, nh = meta["x0"], meta["y0"], meta["nw"], meta["nh"]
    if sx < x0 or sy < y0 or sx >= x0 + nw or sy >= y0 + nh:
        return None
    ix = (sx - x0) / meta["scale"]
    iy = (sy - y0) / meta["scale"]
    return ix, iy


def run_recenter(
    *,
    cv2,
    win: str,
    sw: int,
    sh: int,
    duration_s: float,
    sample_fn: Callable[[], tuple[float, float] | None],
    label: str = "请注视中心点",
) -> tuple[float, float] | None:
    """Show center target; return mean predicted screen_xy (normalized), or None."""
    from apps.ui.text import draw_text

    preds: list[tuple[float, float]] = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < duration_s:
        canvas = np.zeros((sh, sw, 3), dtype=np.uint8)
        canvas[:] = (30, 30, 30)
        cx, cy = sw // 2, sh // 2
        cv2.circle(canvas, (cx, cy), 14, (0, 220, 255), -1)
        cv2.circle(canvas, (cx, cy), 28, (200, 200, 200), 2)
        draw_text(canvas, label, (cx - 80, cy + 60), font_size=22)
        rem = duration_s - (time.monotonic() - t0)
        draw_text(canvas, f"{rem:.1f}s", (cx - 20, cy + 95), font_size=18)
        cv2.imshow(win, canvas)
        key = cv2.waitKey(16) & 0xFF
        if key in (27, ord("q")):
            break
        xy = sample_fn()
        if xy is not None:
            preds.append(xy)
    if len(preds) < 5:
        return None
    mx = float(np.median([p[0] for p in preds]))
    my = float(np.median([p[1] for p in preds]))
    return mx, my


def apply_recenter_offset(
    gaze_model: Any, pred_center: tuple[float, float]
) -> tuple[float, float]:
    """Set GazeModel offset so center predicts (0.5, 0.5); return (dx, dy) applied."""
    dx = pred_center[0] - 0.5
    dy = pred_center[1] - 0.5
    gaze_model.recenter(dx, dy)
    return dx, dy
