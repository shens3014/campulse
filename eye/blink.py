"""EAR / blink state machine / PERCLOS / BlinkEvent list."""

from __future__ import annotations

from collections import deque

import numpy as np

from eye.config import EyeConfig
from eye.landmarks import EAR_L, EAR_R
from eye.types import BlinkEvent, BlinkKind, BlinkPhase, BlinkState


def ear_from_points(points: np.ndarray, indices: tuple[int, int, int, int, int, int]) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|)."""
    p1, p2, p3, p4, p5, p6 = [points[i, :2] for i in indices]
    num = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    den = 2.0 * np.linalg.norm(p1 - p4)
    if den < 1e-6:
        return float("nan")
    return float(num / den)


def mean_ear(points: np.ndarray) -> float | None:
    vals = []
    if points.shape[0] > max(EAR_R):
        e = ear_from_points(points, EAR_R)
        if np.isfinite(e):
            vals.append(e)
    if points.shape[0] > max(EAR_L):
        e = ear_from_points(points, EAR_L)
        if np.isfinite(e):
            vals.append(e)
    if not vals:
        return None
    return float(np.mean(vals))


def ear_each(points: np.ndarray) -> tuple[float | None, float | None]:
    """Return (ear_l, ear_r) for subject left / right eyes."""
    el = er = None
    if points.shape[0] > max(EAR_L):
        e = ear_from_points(points, EAR_L)
        if np.isfinite(e):
            el = float(e)
    if points.shape[0] > max(EAR_R):
        e = ear_from_points(points, EAR_R)
        if np.isfinite(e):
            er = float(e)
    return el, er


class _OpennessBaseline:
    """Per-eye openness normalization (same percentile method as binocular)."""

    def __init__(self) -> None:
        self._hist: deque[tuple[float, float]] = deque()
        self._ear_open: float | None = None
        self._ear_min: float | None = None

    def reset(self) -> None:
        self._hist.clear()
        self._ear_open = None
        self._ear_min = None

    def update(self, t: float, ear: float, cfg: EyeConfig) -> float:
        self._hist.append((t, ear))
        while self._hist and t - self._hist[0][0] > cfg.ear_open_window_s:
            self._hist.popleft()
        ears = np.array([e for _, e in self._hist], dtype=float)
        if len(ears) >= 5:
            self._ear_open = float(np.percentile(ears, cfg.ear_open_percentile))
            p5 = float(np.percentile(ears, cfg.ear_min_percentile))
            if self._ear_min is None:
                self._ear_min = min(p5, 0.4 * self._ear_open)
            else:
                self._ear_min = min(self._ear_min, p5)
        ear_open = self._ear_open if self._ear_open is not None else max(ear, 0.25)
        ear_min = self._ear_min if self._ear_min is not None else 0.4 * ear_open
        den = ear_open - ear_min
        if den < 1e-4:
            return 1.0
        return float(np.clip((ear - ear_min) / den, 0.0, 1.0))


class BlinkDetector:
    def __init__(self, config: EyeConfig | None = None):
        self.config = config or EyeConfig()
        self.reset()

    def reset(self) -> None:
        self._phase: BlinkPhase = "open"
        self._close_start_t: float | None = None
        self._closing_frames = 0
        self._ear_hist: deque[tuple[float, float]] = deque()  # (t, ear)
        self._openness_hist: deque[tuple[float, float]] = deque()
        self._blink_times: deque[float] = deque()
        self._blink_durs: list[float] = []
        self._long_closures = 0
        self._last_blink_dur: float | None = None
        self._ear_open: float | None = None
        self._ear_min: float | None = None
        self._pitch_coef: float = 0.0
        self._iris_y_coef: float = 0.0
        self._calib_samples: list[tuple[float, float, float]] = []  # ear, pitch, iris_y
        self._last_openness: float | None = None
        self._last_t: float | None = None
        self._invalid_since: float | None = None
        # Event tracking
        self.blink_events: list[BlinkEvent] = []
        self._event_min_openness: float | None = None
        self._event_deepest_t: float | None = None
        self._baseline_l = _OpennessBaseline()
        self._baseline_r = _OpennessBaseline()
        self._last_openness_l: float | None = None
        self._last_openness_r: float | None = None

    @property
    def long_closure_count(self) -> int:
        return self._long_closures

    @property
    def blink_count(self) -> int:
        return len(self._blink_durs)

    @property
    def blink_durations(self) -> list[float]:
        return list(self._blink_durs)

    def last_openness_each(self) -> tuple[float | None, float | None]:
        return self._last_openness_l, self._last_openness_r

    def _update_ear_baseline(self, t: float, ear: float) -> None:
        cfg = self.config
        self._ear_hist.append((t, ear))
        while self._ear_hist and t - self._ear_hist[0][0] > cfg.ear_open_window_s:
            self._ear_hist.popleft()
        ears = np.array([e for _, e in self._ear_hist], dtype=float)
        if len(ears) < 5:
            return
        self._ear_open = float(np.percentile(ears, cfg.ear_open_percentile))
        p5 = float(np.percentile(ears, cfg.ear_min_percentile))
        if self._ear_min is None:
            self._ear_min = min(p5, 0.4 * self._ear_open)
        else:
            self._ear_min = min(self._ear_min, p5)

    def _fit_pitch_correction(self) -> None:
        if len(self._calib_samples) < 30:
            return
        arr = np.asarray(self._calib_samples, dtype=float)
        ear, pitch, iris_y = arr[:, 0], arr[:, 1], arr[:, 2]
        A = np.column_stack([np.ones(len(ear)), pitch, iris_y])
        try:
            coef, *_ = np.linalg.lstsq(A, ear, rcond=None)
            self._pitch_coef = float(coef[1])
            self._iris_y_coef = float(coef[2])
        except np.linalg.LinAlgError:
            pass

    def _correct_ear(self, ear: float, pitch: float | None, iris_rel_y: float | None) -> float:
        corr = ear
        if pitch is not None:
            corr = corr - self._pitch_coef * pitch
        if iris_rel_y is not None:
            corr = corr - self._iris_y_coef * iris_rel_y
        return corr

    def _openness(self, ear: float) -> float:
        ear_open = self._ear_open if self._ear_open is not None else max(ear, 0.25)
        ear_min = self._ear_min if self._ear_min is not None else 0.4 * ear_open
        den = ear_open - ear_min
        if den < 1e-4:
            return 1.0
        return float(np.clip((ear - ear_min) / den, 0.0, 1.0))

    def _fast_drop(self, openness: float, t: float) -> bool:
        if self._last_openness is None or self._last_t is None:
            return True
        dt = t - self._last_t
        if dt <= 0:
            return True
        speed = (self._last_openness - openness) / dt
        return speed >= self.config.blink_drop_speed_min

    def _update_rates(self, t: float, openness: float | None) -> tuple[float | None, float | None]:
        cfg = self.config
        while self._blink_times and t - self._blink_times[0] > cfg.rate_window_s:
            self._blink_times.popleft()
        rate = None
        if self._blink_times:
            span = max(t - self._blink_times[0], 1e-3)
            window = min(cfg.rate_window_s, max(span, 1.0))
            rate = 60.0 * len(self._blink_times) / window

        if openness is not None:
            self._openness_hist.append((t, openness))
        while self._openness_hist and t - self._openness_hist[0][0] > cfg.perclos_window_s:
            self._openness_hist.popleft()
        perclos = None
        if self._openness_hist:
            closed = sum(1 for _, o in self._openness_hist if o < 0.2)
            perclos = closed / len(self._openness_hist)
        return rate, perclos

    def _start_event(self, t: float, openness: float) -> None:
        self._event_min_openness = openness
        self._event_deepest_t = t

    def _track_event(self, t: float, openness: float) -> None:
        if self._event_min_openness is None or openness < self._event_min_openness:
            self._event_min_openness = openness
            self._event_deepest_t = t

    def _classify_kind(self, duration_s: float, min_openness: float, is_long: bool) -> BlinkKind:
        cfg = self.config
        if is_long:
            if cfg.intentional_blink_min_s <= duration_s <= cfg.intentional_blink_max_s:
                return "intentional"
            return "long_closure"
        if min_openness > cfg.partial_blink_th:
            return "partial"
        return "blink"

    def _finish_event(
        self,
        t_end: float,
        *,
        is_blink: bool,
        is_long: bool,
    ) -> BlinkEvent | None:
        if self._close_start_t is None or self._event_min_openness is None:
            self._event_min_openness = None
            self._event_deepest_t = None
            return None
        t_start = self._close_start_t
        deepest = self._event_deepest_t if self._event_deepest_t is not None else t_start
        duration = t_end - t_start
        closing_s = max(0.0, deepest - t_start)
        opening_s = max(0.0, t_end - deepest)
        kind = self._classify_kind(duration, self._event_min_openness, is_long=is_long)
        # Only emit for completed blinks or long closures (not aborted closing)
        if not is_blink and not is_long:
            self._event_min_openness = None
            self._event_deepest_t = None
            return None
        ev = BlinkEvent(
            t_start=t_start,
            t_end=t_end,
            duration_s=duration,
            min_openness=float(self._event_min_openness),
            closing_s=closing_s,
            opening_s=opening_s,
            kind=kind,
        )
        self.blink_events.append(ev)
        self._event_min_openness = None
        self._event_deepest_t = None
        return ev

    def update_per_eye(
        self,
        *,
        t: float,
        ear_l: float | None,
        ear_r: float | None,
        valid: bool = True,
    ) -> tuple[float | None, float | None]:
        if not valid:
            return self._last_openness_l, self._last_openness_r
        if ear_l is not None and np.isfinite(ear_l):
            self._last_openness_l = self._baseline_l.update(t, ear_l, self.config)
        if ear_r is not None and np.isfinite(ear_r):
            self._last_openness_r = self._baseline_r.update(t, ear_r, self.config)
        return self._last_openness_l, self._last_openness_r

    def update(
        self,
        *,
        t: float,
        ear: float | None,
        pitch: float | None = None,
        iris_rel_y: float | None = None,
        valid: bool = True,
    ) -> BlinkState:
        cfg = self.config
        if not valid or ear is None or not np.isfinite(ear):
            if self._invalid_since is None:
                self._invalid_since = t
            elif t - self._invalid_since >= cfg.invalid_gap_reset_s:
                self._phase = "open"
                self._close_start_t = None
                self._closing_frames = 0
                self._event_min_openness = None
                self._event_deepest_t = None
            rate, perclos = self._update_rates(t, None)
            return BlinkState(
                ear=None,
                openness=None,
                phase=self._phase,
                blink_completed=False,
                last_blink_duration_s=self._last_blink_dur,
                long_closure=False,
                blink_rate_per_min=rate,
                perclos=perclos,
            )

        self._invalid_since = None
        self._update_ear_baseline(t, ear)

        if pitch is not None and iris_rel_y is not None and len(self._calib_samples) < 500:
            if not self._calib_samples:
                self._calib_t0 = t
            if t - self._calib_t0 <= cfg.pitch_iris_calib_window_s:
                self._calib_samples.append((ear, pitch, iris_rel_y))
                if len(self._calib_samples) in (30, 60, 120, 300):
                    self._fit_pitch_correction()

        ear_c = self._correct_ear(ear, pitch, iris_rel_y)
        openness = self._openness(ear_c)
        blink_completed = False
        long_closure = False
        last_event: BlinkEvent | None = None
        phase = self._phase

        if phase == "open":
            if openness < cfg.close_th and self._fast_drop(openness, t):
                phase = "closing"
                self._closing_frames = 1
                self._close_start_t = t
                self._start_event(t, openness)
            elif openness < cfg.close_th:
                pass
        elif phase == "closing":
            self._track_event(t, openness)
            if openness < cfg.close_th:
                self._closing_frames += 1
                if self._closing_frames >= cfg.closing_confirm_frames:
                    phase = "closed"
                    if self._close_start_t is None:
                        self._close_start_t = t
            elif openness >= cfg.open_th:
                phase = "open"
                self._closing_frames = 0
                self._close_start_t = None
                self._event_min_openness = None
                self._event_deepest_t = None
        elif phase == "closed":
            self._track_event(t, openness)
            dur = t - (self._close_start_t or t)
            if openness >= cfg.open_th:
                phase = "opening"
            elif dur > cfg.max_blink_s:
                long_closure = True
        elif phase == "opening":
            self._track_event(t, openness)
            dur = t - (self._close_start_t or t)
            if openness >= cfg.open_th:
                if cfg.min_blink_s <= dur <= cfg.max_blink_s:
                    blink_completed = True
                    self._blink_times.append(t)
                    self._blink_durs.append(dur)
                    self._last_blink_dur = dur
                    last_event = self._finish_event(t, is_blink=True, is_long=False)
                elif dur > cfg.max_blink_s:
                    self._long_closures += 1
                    long_closure = True
                    last_event = self._finish_event(t, is_blink=False, is_long=True)
                else:
                    self._event_min_openness = None
                    self._event_deepest_t = None
                phase = "open"
                self._close_start_t = None
                self._closing_frames = 0
            elif openness < cfg.close_th:
                phase = "closed"

        if phase == "closed" and self._close_start_t is not None:
            if t - self._close_start_t > cfg.max_blink_s:
                long_closure = True

        self._phase = phase
        self._last_openness = openness
        self._last_t = t
        rate, perclos = self._update_rates(t, openness)

        return BlinkState(
            ear=ear,
            openness=openness,
            phase=phase,
            blink_completed=blink_completed,
            last_blink_duration_s=self._last_blink_dur,
            long_closure=long_closure,
            blink_rate_per_min=rate,
            perclos=perclos,
            last_event=last_event,
        )
