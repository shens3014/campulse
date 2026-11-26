"""Shared fusion timeline: eye frames, BVP samples, and events."""

from __future__ import annotations

from collections import deque

import numpy as np

from affect.types import AffectFrame, ExpressionEvent
from eye.types import EyeExtras, FrameEyeState
from fusion.config import FusionConfig, TimelineConfig
from fusion.types import BvpChunk, BvpSeries, EyeSeries, TimelineEvent


class Timeline:
    def __init__(self, config: FusionConfig | TimelineConfig | None = None):
        if isinstance(config, FusionConfig):
            self.config = config.timeline
        else:
            self.config = config or TimelineConfig()
        self._eye: deque[tuple[FrameEyeState, EyeExtras | None]] = deque()
        self._affect: deque[AffectFrame] = deque()
        self._affect_events: list[ExpressionEvent] = []
        self._bvp_t: deque[float] = deque()
        self._bvp_raw: deque[float] = deque()
        self._bvp_filt: deque[float] = deque()
        self._events: list[TimelineEvent] = []
        self.t0: float | None = None

    def set_t0(self, t_abs: float) -> None:
        if self.t0 is None:
            self.t0 = float(t_abs)

    def rel(self, t_abs: float) -> float:
        if self.t0 is None:
            self.t0 = float(t_abs)
        return float(t_abs) - self.t0

    def add_eye(self, state: FrameEyeState, extras: EyeExtras | None = None) -> None:
        ex = extras if extras is not None else getattr(state, "extras", None)
        self._eye.append((state, ex))
        self.trim(self.config.keep_s)

    def add_affect(self, frame: AffectFrame) -> None:
        self._affect.append(frame)
        evs = getattr(frame, "_events_this_frame", None) or []
        if frame.event_completed is not None and frame.event_completed not in evs:
            evs = list(evs) + [frame.event_completed]
        for ev in evs:
            self._affect_events.append(ev)
        self.trim(self.config.keep_s)

    def add_bvp(self, chunk: BvpChunk) -> None:
        for t, raw, filt in zip(chunk.t, chunk.bvp_raw, chunk.bvp_filtered):
            self._bvp_t.append(float(t))
            self._bvp_raw.append(float(raw))
            self._bvp_filt.append(float(filt))
        self.trim(self.config.keep_s)

    def add_event(self, event: TimelineEvent) -> None:
        self._events.append(event)

    def eye_slice(self, t0: float, t1: float) -> EyeSeries:
        frames: list[FrameEyeState] = []
        extras: list[EyeExtras | None] = []
        for state, ex in self._eye:
            if t0 <= state.t < t1:
                frames.append(state)
                extras.append(ex)
        return EyeSeries(frames=frames, extras=extras)

    def affect_slice(self, t0: float, t1: float) -> list[AffectFrame]:
        return [f for f in self._affect if t0 <= f.t < t1]

    def affect_events_slice(self, t0: float, t1: float) -> list[ExpressionEvent]:
        return [e for e in self._affect_events if t0 <= e.t_end < t1]

    def bvp_slice(self, t0: float, t1: float) -> BvpSeries:
        ts, raw, filt = [], [], []
        for t, r, f in zip(self._bvp_t, self._bvp_raw, self._bvp_filt):
            if t0 <= t < t1:
                ts.append(t)
                raw.append(r)
                filt.append(f)
        return BvpSeries(
            t=np.asarray(ts, dtype=float),
            bvp_raw=np.asarray(raw, dtype=float),
            bvp_filtered=np.asarray(filt, dtype=float),
        )

    def events_slice(self, t0: float, t1: float) -> list[TimelineEvent]:
        return [e for e in self._events if t0 <= e.t < t1]

    def trim(self, keep_s: float) -> None:
        if not self._eye and not self._bvp_t:
            return
        now = None
        if self._eye:
            now = self._eye[-1][0].t
        if self._bvp_t:
            bt = self._bvp_t[-1]
            now = bt if now is None else max(now, bt)
        if now is None:
            return
        cutoff = now - keep_s
        while self._eye and self._eye[0][0].t < cutoff:
            self._eye.popleft()
        while self._affect and self._affect[0].t < cutoff:
            self._affect.popleft()
        while self._bvp_t and self._bvp_t[0] < cutoff:
            self._bvp_t.popleft()
            self._bvp_raw.popleft()
            self._bvp_filt.popleft()
        # Events are kept for the whole session (design §4.3).

    @property
    def n_eye(self) -> int:
        return len(self._eye)

    @property
    def n_affect(self) -> int:
        return len(self._affect)

    @property
    def n_bvp(self) -> int:
        return len(self._bvp_t)

    @property
    def events(self) -> list[TimelineEvent]:
        return list(self._events)

    @property
    def affect_events(self) -> list[ExpressionEvent]:
        return list(self._affect_events)
