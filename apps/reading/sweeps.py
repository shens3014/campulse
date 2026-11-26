"""Return-sweep (newline saccade) detection from iris_rel_x (§11.3)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fusion.config import ReadingConfig


@dataclass
class IrisSample:
    t: float
    iris_rel_x: float
    iris_rel_y: float | None = None
    valid: bool = True
    blink: bool = False


@dataclass
class ReturnSweep:
    t: float
    amplitude: float


@dataclass
class SweepDetector:
    config: ReadingConfig = field(default_factory=ReadingConfig)
    amplitudes: list[float] = field(default_factory=list)
    _buf: list[IrisSample] = field(default_factory=list)
    _last_t: float = -1e9

    @property
    def A(self) -> float:
        if len(self.amplitudes) >= 3:
            return float(np.median(np.abs(self.amplitudes[-10:])))
        return float(self.config.sweep_init_amp)

    def push(self, sample: IrisSample) -> ReturnSweep | None:
        """Online detector; returns event when a return sweep is found."""
        self._buf.append(sample)
        # Keep ~2 s
        t_cut = sample.t - 2.5
        self._buf = [s for s in self._buf if s.t >= t_cut]
        return self._check()

    def _check(self) -> ReturnSweep | None:
        cfg = self.config
        if len(self._buf) < 4:
            return None
        t_end = self._buf[-1].t
        if t_end - self._last_t < cfg.sweep_window_s:
            return None
        # Candidate window: last sweep_window_s
        win = [s for s in self._buf if s.t >= t_end - cfg.sweep_window_s]
        if len(win) < 2:
            return None
        if any((not s.valid) or s.blink for s in win):
            return None
        dx = win[-1].iris_rel_x - win[0].iris_rel_x
        thr = -cfg.sweep_amp_frac * self.A
        if dx >= thr:
            return None
        # Precondition: positive drift over previous sweep_pre_s
        pre = [
            s
            for s in self._buf
            if t_end - cfg.sweep_window_s - cfg.sweep_pre_s <= s.t < t_end - cfg.sweep_window_s
        ]
        if len(pre) < 3:
            return None
        if any((not s.valid) or s.blink for s in pre):
            return None
        xs = np.array([s.iris_rel_x for s in pre], dtype=float)
        ts = np.array([s.t for s in pre], dtype=float)
        # linear slope
        t0 = ts - ts.mean()
        if np.allclose(t0, 0):
            return None
        slope = float(np.dot(t0, xs - xs.mean()) / np.dot(t0, t0))
        if slope <= 0:
            return None
        # Exclude if y moves upward a lot (regression to previous line)
        ys = [s.iris_rel_y for s in win if s.iris_rel_y is not None]
        if len(ys) >= 2 and (ys[-1] - ys[0]) < -0.05:
            return None
        amp = float(-dx)
        self.amplitudes.append(amp)
        self._last_t = t_end
        return ReturnSweep(t=t_end, amplitude=amp)


def detect_return_sweeps(
    samples: list[IrisSample],
    *,
    config: ReadingConfig | None = None,
) -> list[ReturnSweep]:
    """Offline batch detection."""
    det = SweepDetector(config=config or ReadingConfig())
    out: list[ReturnSweep] = []
    for s in samples:
        ev = det.push(s)
        if ev is not None:
            out.append(ev)
    return out
