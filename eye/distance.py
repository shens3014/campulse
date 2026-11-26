"""Screen-distance estimate from outer-canthal pixel span (§5.3)."""

from __future__ import annotations

import math


def estimate_distance_cm(
    canthal_px: float | None,
    yaw_deg: float | None = None,
    *,
    canthal_px_ref: float | None = None,
    distance_calib_cm: float | None = None,
    image_width_px: float | None = None,
    adult_canthal_cm: float = 9.0,
) -> float | None:
    """Pinhole: D ≈ k / (canthal_px / cos(yaw)).

    With calibration: k = D_calib * canthal_px_ref.
    Without: k ≈ f_px * adult_canthal_cm with f_px ≈ image_width.
    """
    if canthal_px is None or canthal_px <= 1e-3:
        return None
    yaw = 0.0 if yaw_deg is None else float(yaw_deg)
    # Avoid /0 near profile view
    cos_yaw = max(math.cos(math.radians(yaw)), 0.2)
    corrected = canthal_px / cos_yaw

    if canthal_px_ref is not None and distance_calib_cm is not None and canthal_px_ref > 1e-3:
        k = float(distance_calib_cm) * float(canthal_px_ref)
    elif image_width_px is not None and image_width_px > 1e-3:
        k = float(image_width_px) * float(adult_canthal_cm)
    else:
        return None

    return float(k / corrected)


def distance_band(distance_cm: float | None, *, near_cm: float = 40.0, far_cm: float = 80.0) -> str:
    """Coarse UI label when uncalibrated (±20%)."""
    if distance_cm is None:
        return "unknown"
    if distance_cm < near_cm:
        return "near"
    if distance_cm > far_cm:
        return "far"
    return "ok"
