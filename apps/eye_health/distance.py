"""Near-screen distance monitoring (§8.1)."""

from __future__ import annotations

from dataclasses import dataclass

from eye.distance import distance_band, estimate_distance_cm
from eye.types import FrameEyeState
from fusion.config import HealthConfig


@dataclass
class DistanceAlert:
    kind: str  # "near" | "posture"
    t: float
    message: str
    distance_cm: float | None = None


class DistanceMonitor:
    def __init__(self, config: HealthConfig | None = None):
        self.cfg = config or HealthConfig()
        self._near_since: float | None = None
        self._posture_since: float | None = None
        self.last_distance_cm: float | None = None
        self.pitch_baseline: float | None = None
        self._pitch_samples: list[float] = []

    def update_baseline_pitch(self, pitch: float) -> None:
        self._pitch_samples.append(pitch)
        if len(self._pitch_samples) >= 30:
            import numpy as np

            self.pitch_baseline = float(np.median(self._pitch_samples[-300:]))

    def update(
        self,
        state: FrameEyeState,
        *,
        canthal_px_ref: float | None = None,
        distance_calib_cm: float | None = None,
        image_width_px: float | None = None,
    ) -> DistanceAlert | None:
        cfg = self.cfg
        alert = None
        if state.pose.ok:
            self.update_baseline_pitch(state.pose.pitch)

        dist = None
        if state.extras is not None and state.extras.distance_cm is not None:
            dist = state.extras.distance_cm
        elif state.extras is not None and state.extras.canthal_px is not None:
            dist = estimate_distance_cm(
                state.extras.canthal_px,
                state.pose.yaw if state.pose.ok else None,
                canthal_px_ref=canthal_px_ref,
                distance_calib_cm=distance_calib_cm,
                image_width_px=image_width_px,
            )
        self.last_distance_cm = dist

        t = state.t
        if dist is not None and dist < cfg.near_cm and state.quality.valid:
            if self._near_since is None:
                self._near_since = t
            elif t - self._near_since >= cfg.near_hold_s:
                alert = DistanceAlert(
                    kind="near",
                    t=t,
                    message="离屏幕有点近了，稍微退开一点",
                    distance_cm=dist,
                )
                self._near_since = t  # re-arm after another hold
        else:
            self._near_since = None

        # Optional posture
        if state.pose.ok and self.pitch_baseline is not None:
            bad = (
                state.pose.pitch - self.pitch_baseline < cfg.posture_pitch_th
                or abs(state.pose.roll) > cfg.posture_roll_th
            )
            if bad:
                if self._posture_since is None:
                    self._posture_since = t
                elif t - self._posture_since >= cfg.posture_hold_s and alert is None:
                    alert = DistanceAlert(
                        kind="posture",
                        t=t,
                        message="低头 / 歪头时间较长，调整一下姿势吧",
                        distance_cm=dist,
                    )
                    self._posture_since = t
            else:
                self._posture_since = None

        return alert

    def band(self) -> str:
        return distance_band(self.last_distance_cm, near_cm=self.cfg.near_cm)
