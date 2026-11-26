"""One Euro filter smoke tests."""

from __future__ import annotations

from eye.filters import OneEuroFilter, Vec2OneEuro


def test_step_response_and_freeze():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.01)
    y0 = f.filter(0.0, 0.0)
    assert y0 == 0.0
    y1 = f.filter(1.0, 0.1)
    assert 0.0 < y1 < 1.0
    f.freeze()
    y2 = f.filter(5.0, 1.0)
    assert y2 == 5.0  # reset after freeze


def test_vec2():
    v = Vec2OneEuro()
    x, y = v.filter((1.0, 2.0), 0.0)
    assert (x, y) == (1.0, 2.0)
