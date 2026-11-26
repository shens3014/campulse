"""Distance estimate tests."""

from __future__ import annotations

import math

from eye.distance import distance_band, estimate_distance_cm


def test_calibrated_distance_inverse():
    # At calibration: canthal_px_ref=100, D=55 → k=5500
    # At same pose: D ≈ 55
    d = estimate_distance_cm(100.0, 0.0, canthal_px_ref=100.0, distance_calib_cm=55.0)
    assert d is not None
    assert abs(d - 55.0) < 1e-6
    # Closer: larger canthal → smaller D
    d2 = estimate_distance_cm(120.0, 0.0, canthal_px_ref=100.0, distance_calib_cm=55.0)
    assert d2 is not None and d2 < d


def test_yaw_correction():
    d0 = estimate_distance_cm(100.0, 0.0, canthal_px_ref=100.0, distance_calib_cm=55.0)
    # Same projected canthal at yaw means true canthal larger after /cos → larger D estimate wait:
    # corrected = canthal/cos(yaw) grows with yaw → D shrinks for same pixel span
    d30 = estimate_distance_cm(100.0, 30.0, canthal_px_ref=100.0, distance_calib_cm=55.0)
    assert d0 is not None and d30 is not None
    assert d30 < d0
    assert abs(d30 - 55.0 * math.cos(math.radians(30))) < 1e-6


def test_uncalibrated_band():
    d = estimate_distance_cm(200.0, 0.0, image_width_px=1280.0, adult_canthal_cm=9.0)
    assert d is not None
    assert distance_band(d) in ("near", "ok", "far")
    assert distance_band(30.0) == "near"
    assert distance_band(90.0) == "far"
