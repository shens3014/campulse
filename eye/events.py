"""I-VT fixation / saccade classification (experimental)."""

from __future__ import annotations

from collections import deque

import numpy as np

from eye.config import EyeConfig
from eye.types import EventState


class EventClassifier:
    def __init__(self, config: EyeConfig | None = None):
        self.config = config or EyeConfig()
        self.reset()

    def reset(self) -> None:
        self._buf: deque[tuple[float, tuple[float, float] | None]] = deque(maxlen=5)
        self._label = "unknown"
        self._fix_count = 0
        self._saccade_count = 0
        self._seg_start_t: float | None = None
        self._seg_label = "unknown"
        self._last_fix_xy: tuple[float, float] | None = None
        self._last_fix_end_t: float | None = None

    @property
    def fixation_count(self) -> int:
        return self._fix_count

    @property
    def saccade_count(self) -> int:
        return self._saccade_count

    def _central_diff_speed(self) -> float | None:
        if len(self._buf) < 3:
            return None
        t0, a0 = self._buf[-3]
        t1, a1 = self._buf[-1]
        if a0 is None or a1 is None:
            return None
        dt = t1 - t0
        if dt <= 1e-6:
            return None
        return float(np.hypot(a1[0] - a0[0], a1[1] - a0[1]) / dt)

    def _iris_speed(self) -> float | None:
        if len(self._buf) < 3:
            return None
        t0, a0 = self._buf[-3]
        t1, a1 = self._buf[-1]
        if a0 is None or a1 is None:
            return None
        dt = t1 - t0
        if dt <= 1e-6:
            return None
        return float(np.hypot(a1[0] - a0[0], a1[1] - a0[1]) / dt)

    def update(
        self,
        *,
        t: float,
        angle_deg: tuple[float, float] | None,
        iris_rel: tuple[float, float] | None = None,
        calibrated: bool = False,
    ) -> EventState:
        cfg = self.config
        sample = angle_deg if calibrated else iris_rel
        self._buf.append((t, sample))

        if sample is None:
            self._label = "unknown"
            return EventState(label="unknown", velocity_deg_s=None)

        if calibrated:
            vel = self._central_diff_speed()
            if vel is None:
                return EventState(label=self._label, velocity_deg_s=None)

            if vel < cfg.fixation_vel_deg_s:
                new_label = "fixation"
            elif vel > cfg.saccade_vel_deg_s:
                new_label = "saccade"
            else:
                new_label = self._label if self._label != "unknown" else "fixation"

            self._update_segments(t, new_label, sample)
            self._label = new_label
            return EventState(label=new_label, velocity_deg_s=vel)

        # Uncalibrated: only flag large eye motion
        speed = self._iris_speed()
        if speed is not None and speed > cfg.iris_rel_saccade_speed:
            self._label = "saccade"
            return EventState(label="saccade", velocity_deg_s=None)
        self._label = "unknown"
        return EventState(label="unknown", velocity_deg_s=None)

    def _update_segments(
        self, t: float, label: str, xy: tuple[float, float]
    ) -> None:
        cfg = self.config
        if self._seg_label != label:
            # close previous
            if self._seg_label == "fixation" and self._seg_start_t is not None:
                dur = t - self._seg_start_t
                if dur >= cfg.min_fixation_s:
                    # merge with previous fixation if close
                    if (
                        self._last_fix_xy is not None
                        and self._last_fix_end_t is not None
                        and (self._seg_start_t - self._last_fix_end_t) < cfg.merge_fixation_gap_s
                        and np.hypot(xy[0] - self._last_fix_xy[0], xy[1] - self._last_fix_xy[1])
                        < cfg.merge_fixation_gap_deg
                    ):
                        pass  # do not increment again
                    else:
                        self._fix_count += 1
                    self._last_fix_xy = xy
                    self._last_fix_end_t = t
            elif self._seg_label == "saccade" and self._seg_start_t is not None:
                self._saccade_count += 1
            self._seg_label = label
            self._seg_start_t = t
        elif self._seg_start_t is None:
            self._seg_start_t = t
