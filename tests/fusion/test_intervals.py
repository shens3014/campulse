"""IntervalSet unit tests (no camera)."""

from __future__ import annotations

import numpy as np

from fusion.intervals import Interval, IntervalSet


def test_union_merge():
    a = IntervalSet([(0.0, 1.0), (2.0, 3.0)])
    b = IntervalSet([(0.5, 2.5)])
    u = a.union(b)
    assert len(u) == 1
    assert u.intervals[0] == Interval(0.0, 3.0)


def test_intersect():
    a = IntervalSet([(0.0, 2.0), (5.0, 8.0)])
    b = IntervalSet([(1.0, 6.0)])
    i = a.intersect(b)
    assert [(x.start, x.end) for x in i] == [(1.0, 2.0), (5.0, 6.0)]


def test_dilate():
    s = IntervalSet([(1.0, 2.0)])
    d = s.dilate(0.2, 0.3)
    assert d.intervals[0] == Interval(0.8, 2.3)


def test_coverage_and_contains():
    s = IntervalSet([(1.0, 2.0), (3.0, 4.0)])
    assert abs(s.coverage(0.0, 5.0) - 0.4) < 1e-9
    assert s.contains(1.5)
    assert not s.contains(2.5)
    assert not s.contains(4.0)  # half-open


def test_empty_and_boundary():
    empty = IntervalSet()
    assert len(empty) == 0
    assert empty.coverage(0, 1) == 0.0
    assert not empty.contains(0.0)
    # Touching intervals merge
    s = IntervalSet([(0.0, 1.0), (1.0, 2.0)])
    assert len(s) == 1
    assert s.intervals[0] == Interval(0.0, 2.0)


def test_mask_samples():
    s = IntervalSet([(1.0, 2.0), (4.0, 5.0)])
    ts = np.array([0.5, 1.0, 1.5, 2.0, 4.5, 5.0])
    m = s.mask_samples(ts)
    assert m.tolist() == [False, True, True, False, True, False]
