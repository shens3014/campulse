"""A13 pacer phase and lock score on synthetic pulse intervals."""

import pytest

from fusion.breathing_coach import pace_lock, pace_phase, synthetic_ibi, validate_pace


def test_phase_boundaries():
    assert pace_phase(0, 4, 6) == ("inhale", 0.0)
    assert pace_phase(3.99, 4, 6)[0] == "inhale"
    phase, progress = pace_phase(4, 4, 6)
    assert phase == "exhale"
    assert progress == pytest.approx(0.0)
    assert pace_phase(10, 4, 6)[0] == "inhale"
    inhale = [pace_phase(i * 0.01, 4, 6)[0] for i in range(0, 400)]
    assert all(name == "inhale" for name in inhale)
    assert pace_phase(4.0, 4, 6)[0] == "exhale"


def test_pace_outside_resonance_band_is_rejected():
    validate_pace(4, 6)
    with pytest.raises(ValueError):
        validate_pace(2, 4)


def test_lock_high_at_target_frequency_and_low_when_faster():
    matched = pace_lock(synthetic_ibi(0.1), 0.1)
    other = pace_lock(synthetic_ibi(0.25), 0.1)
    assert matched.lock is not None and matched.lock >= 0.45
    assert other.lock is not None and other.lock <= 0.25
    assert matched.reasons == []


def test_short_series_is_refused():
    result = pace_lock(synthetic_ibi(0.1, n=8), 0.1)
    assert result.lock is None
    assert "short" in result.reasons
