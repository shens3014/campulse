"""Duty-cycle scheduler for low-power eye-health monitoring (§8.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from fusion.config import HealthConfig

Mode = Literal["low", "sample", "sleep"]


@dataclass
class SchedulerState:
    mode: Mode
    target_fps: float
    process_blinks: bool


class HealthScheduler:
    def __init__(self, config: HealthConfig | None = None):
        self.cfg = config or HealthConfig()
        self.mode: Mode = "low"
        self._t0: float | None = None
        self._cycle_t0: float | None = None
        self._no_face_since: float | None = None
        self._last_emit_t: float | None = None

    def reset(self) -> None:
        self.mode = "low"
        self._t0 = None
        self._cycle_t0 = None
        self._no_face_since = None
        self._last_emit_t = None

    def update(self, t: float, face_present: bool | None = None) -> SchedulerState:
        """Advance time and update face presence when a detection is available."""
        cfg = self.cfg
        if self._t0 is None:
            self._t0 = t
            self._cycle_t0 = t

        if face_present:
            self._no_face_since = None
            if self.mode == "sleep":
                self.mode = "low"
                self._cycle_t0 = t
        elif face_present is not None and self._no_face_since is None:
            self._no_face_since = t
        if self._no_face_since is not None and t - self._no_face_since >= cfg.sleep_after_no_face_s:
            self.mode = "sleep"

        if self.mode != "sleep":
            # cycle: mostly low fps, burst sample every sample_every_s
            assert self._cycle_t0 is not None
            elapsed = t - self._cycle_t0
            phase = elapsed % (cfg.sample_every_s + cfg.sample_dur_s)
            # Actually: every sample_every_s, run sample_dur_s at 30fps
            # Simpler: within each sample_every_s window, last sample_dur_s are sample mode
            cycle = elapsed % cfg.sample_every_s
            if cycle >= cfg.sample_every_s - cfg.sample_dur_s:
                self.mode = "sample"
            else:
                self.mode = "low"

        fps = {
            "low": cfg.low_fps,
            "sample": cfg.sample_fps,
            "sleep": cfg.sleep_fps,
        }[self.mode]
        return SchedulerState(
            mode=self.mode,
            target_fps=fps,
            process_blinks=(self.mode == "sample"),
        )

    def should_process_frame(self, t: float, state: SchedulerState) -> bool:
        if self._last_emit_t is None:
            self._last_emit_t = t
            return True
        min_dt = 1.0 / max(state.target_fps, 0.1)
        if t - self._last_emit_t >= min_dt - 1e-3:
            self._last_emit_t = t
            return True
        return False
