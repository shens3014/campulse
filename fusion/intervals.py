"""Sorted, non-overlapping half-open interval sets [start, end)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Interval:
    start: float
    end: float

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"Interval end < start: [{self.start}, {self.end})")


class IntervalSet:
    """Sorted non-overlapping [start, end) intervals."""

    def __init__(self, intervals: list[Interval] | list[tuple[float, float]] | None = None):
        raw: list[Interval] = []
        for it in intervals or []:
            if isinstance(it, Interval):
                raw.append(it)
            else:
                s, e = it
                raw.append(Interval(float(s), float(e)))
        self._intervals = _normalize(raw)

    def __iter__(self):
        return iter(self._intervals)

    def __len__(self) -> int:
        return len(self._intervals)

    def __bool__(self) -> bool:
        return bool(self._intervals)

    def __repr__(self) -> str:
        parts = ", ".join(f"[{i.start:.3f},{i.end:.3f})" for i in self._intervals)
        return f"IntervalSet([{parts}])"

    @property
    def intervals(self) -> list[Interval]:
        return list(self._intervals)

    def union(self, other: "IntervalSet") -> "IntervalSet":
        return IntervalSet(self._intervals + other._intervals)

    def intersect(self, other: "IntervalSet") -> "IntervalSet":
        out: list[Interval] = []
        i = j = 0
        a, b = self._intervals, other._intervals
        while i < len(a) and j < len(b):
            s = max(a[i].start, b[j].start)
            e = min(a[i].end, b[j].end)
            if e > s:
                out.append(Interval(s, e))
            if a[i].end < b[j].end:
                i += 1
            else:
                j += 1
        return IntervalSet(out)

    def dilate(self, pre: float, post: float) -> "IntervalSet":
        if pre < 0 or post < 0:
            raise ValueError("dilate pre/post must be >= 0")
        return IntervalSet(
            [Interval(i.start - pre, i.end + post) for i in self._intervals]
        )

    def coverage(self, t0: float, t1: float) -> float:
        """Fraction of [t0, t1) covered by this set."""
        if t1 <= t0:
            return 0.0
        span = t1 - t0
        covered = 0.0
        for it in self._intervals:
            s = max(it.start, t0)
            e = min(it.end, t1)
            if e > s:
                covered += e - s
        return float(min(1.0, covered / span))

    def contains(self, t: float) -> bool:
        for it in self._intervals:
            if it.start <= t < it.end:
                return True
            if it.start > t:
                break
        return False

    def mask_samples(self, ts: np.ndarray | list[float]) -> np.ndarray:
        """Boolean mask True where sample time falls inside any interval."""
        arr = np.asarray(ts, dtype=float)
        out = np.zeros(arr.shape, dtype=bool)
        if arr.size == 0 or not self._intervals:
            return out
        # Two-pointer sweep over sorted intervals and sorted times if possible
        if np.all(arr[1:] >= arr[:-1]):
            j = 0
            n = len(self._intervals)
            for i, t in enumerate(arr):
                while j < n and self._intervals[j].end <= t:
                    j += 1
                if j < n and self._intervals[j].start <= t < self._intervals[j].end:
                    out[i] = True
            return out
        for i, t in enumerate(arr):
            out[i] = self.contains(float(t))
        return out


def _normalize(intervals: list[Interval]) -> list[Interval]:
    if not intervals:
        return []
    items = sorted(
        (Interval(i.start, i.end) for i in intervals if i.end > i.start),
        key=lambda x: (x.start, x.end),
    )
    if not items:
        return []
    merged = [items[0]]
    for it in items[1:]:
        last = merged[-1]
        if it.start <= last.end:
            merged[-1] = Interval(last.start, max(last.end, it.end))
        else:
            merged.append(it)
    return merged
