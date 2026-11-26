"""A11 recovery timing from synthetic HR / RMSSD series."""

from fusion.states.recovery import (
    RecoveryPoint,
    recovery_from_series,
    recovery_panel_text,
)


def _point(t, hr, rmssd=40.0, speech=0.0, hr_cov=1.0):
    return RecoveryPoint(
        t=t,
        hr=hr,
        rmssd=rmssd,
        hr_cov=hr_cov,
        rmssd_cov=1.0,
        speech_ratio=speech,
        motion_ratio=0.0,
    )


def _series():
    """Calm 0–60, stress 60–120, then a 30 s linear return to 70."""
    points = []
    for t in range(0, 60, 5):
        points.append(_point(t, 70))
    for t in range(60, 120, 5):
        points.append(_point(t, 90, rmssd=20))
    for t in range(120, 241, 5):
        if t <= 150:
            hr = 90 - 20 * (t - 120) / 30
        else:
            hr = 70
        rmssd = 20 + 20 * min(1.0, max(0.0, (t - 120) / 30))
        points.append(_point(t, hr, rmssd=rmssd))
    return points


def test_hr_returns_near_thirty_seconds():
    est = recovery_from_series(_series(), event_t=120, ref_end=60, now=200)
    assert est.status == "returned"
    assert est.hr_return_s is not None
    assert abs(est.hr_return_s - 30) <= 10


def test_stays_high_until_horizon():
    points = [_point(t, 70) for t in range(0, 60, 5)]
    points += [_point(t, 95) for t in range(60, 400, 5)]
    est = recovery_from_series(points, event_t=120, ref_end=60, now=120 + 180)
    assert est.status == "not_returned"
    assert est.hr_return_s is None
    assert "not_returned" in est.reasons


def test_low_coverage_rejects():
    points = [_point(t, 70) for t in range(0, 60, 5)]
    for i, t in enumerate(range(120, 160, 5)):
        points.append(_point(t, 70, hr_cov=1.0 if i % 2 == 0 else 0.0))
    est = recovery_from_series(points, event_t=120, ref_end=60, now=200)
    assert est.status == "rejected"
    assert "low_coverage" in est.reasons


def test_short_reference_rejects():
    points = [_point(0, 70), _point(5, 70)]
    points += [_point(t, 70) for t in range(120, 200, 5)]
    est = recovery_from_series(points, event_t=120, ref_end=60, now=200)
    assert est.status == "rejected"
    assert "pre_hr_short" in est.reasons


def test_speech_rejects():
    points = [_point(t, 70) for t in range(0, 60, 5)]
    points += [_point(t, 70, speech=0.5) for t in range(120, 200, 5)]
    est = recovery_from_series(points, event_t=120, ref_end=60, now=200)
    assert est.status == "rejected"
    assert "speech" in est.reasons
    assert est.hr_return_s is None


def test_rmssd_not_depressed_is_not_zero_seconds():
    points = []
    for t in range(0, 60, 5):
        points.append(_point(t, 70, rmssd=40))
    for t in range(60, 120, 5):
        points.append(_point(t, 90, rmssd=40))
    for t in range(120, 220, 5):
        hr = 90 - 20 * min(1.0, (t - 120) / 30)
        points.append(_point(t, hr, rmssd=40))
    est = recovery_from_series(points, event_t=120, ref_end=60, now=200)
    assert est.status == "returned"
    assert est.rmssd_return_s is None
    assert "rmssd_not_depressed" in est.reasons
    text = recovery_panel_text(est)
    assert "没有明显下降" in text
    assert "约 0 秒" not in text
