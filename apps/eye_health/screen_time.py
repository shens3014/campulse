"""On-screen gaze timing and 20-20-20 rest logic (§8.2)."""

from __future__ import annotations

from dataclasses import dataclass

from eye.types import FrameEyeState
from fusion.config import HealthConfig


@dataclass
class RestPrompt:
    kind: str  # "202020" | "202020_nudge"
    t: float
    message: str


class ScreenTimeTracker:
    def __init__(self, config: HealthConfig | None = None):
        self.cfg = config or HealthConfig()
        self.on_screen_accum_s = 0.0
        self._last_t: float | None = None
        self._away_s = 0.0
        self._prompt_pending = False
        self._last_prompt_t: float | None = None
        self.rest_completed = 0
        self.looking_on_screen = False

    def reset(self) -> None:
        self.on_screen_accum_s = 0.0
        self._last_t = None
        self._away_s = 0.0
        self._prompt_pending = False
        self._last_prompt_t = None
        self.rest_completed = 0

    def is_on_screen(self, state: FrameEyeState, *, pitch_baseline: float | None = None) -> bool:
        if not state.quality.valid:
            return False
        cfg = self.cfg
        # Calibrated
        if state.gaze.screen_xy is not None:
            x, y = state.gaze.screen_xy
            m = cfg.screen_margin
            return (-m) <= x <= (1.0 + m) and (-m) <= y <= (1.0 + m)
        # Uncalibrated direction
        d = state.gaze.direction
        if d == "center":
            return True
        if d in ("up", "down") and state.pose.ok and pitch_baseline is not None:
            return abs(state.pose.pitch - pitch_baseline) <= cfg.pitch_screen_tol_deg
        return False

    def update(self, state: FrameEyeState, *, pitch_baseline: float | None = None) -> RestPrompt | None:
        t = state.t
        on = self.is_on_screen(state, pitch_baseline=pitch_baseline)
        self.looking_on_screen = on
        if self._last_t is None:
            self._last_t = t
            return None
        dt = max(0.0, t - self._last_t)
        self._last_t = t

        prompt = None
        if on:
            self._away_s = 0.0
            self.on_screen_accum_s += dt
            if self.on_screen_accum_s >= self.cfg.screen_streak_s and not self._prompt_pending:
                self._prompt_pending = True
                self._last_prompt_t = t
                prompt = RestPrompt(
                    kind="202020",
                    t=t,
                    message="已经连续看屏幕约 20 分钟，看看远处大约 20 秒吧",
                )
            elif (
                self._prompt_pending
                and self._last_prompt_t is not None
                and t - self._last_prompt_t >= self.cfg.rest_nudge_s
            ):
                self._last_prompt_t = t
                prompt = RestPrompt(
                    kind="202020_nudge",
                    t=t,
                    message="提醒：视线离开屏幕休息一下吧",
                )
        else:
            self._away_s += dt
            if self._away_s >= self.cfg.rest_confirm_s:
                # Completed a rest
                if self._prompt_pending or self.on_screen_accum_s >= self.cfg.screen_streak_s * 0.5:
                    self.rest_completed += 1
                self.on_screen_accum_s = 0.0
                self._prompt_pending = False
                self._last_prompt_t = None
            elif self._away_s < self.cfg.leave_clear_s:
                # brief glance away — keep accumulating as if still on screen
                self.on_screen_accum_s += dt
        return prompt
