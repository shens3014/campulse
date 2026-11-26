"""Blink command detector: intentional / double / optional wink (§12.2)."""

from __future__ import annotations

from dataclasses import dataclass, field

from eye.types import BlinkEvent
from fusion.config import InteractConfig


@dataclass
class BlinkCommand:
    t: float
    kind: str  # intentional | double | wink_left | wink_right


@dataclass
class BlinkCommandDetector:
    config: InteractConfig = field(default_factory=InteractConfig)
    _last_blink_t: float | None = None
    _wink_start: float | None = None
    _wink_side: str | None = None
    last_command: BlinkCommand | None = None

    def on_blink_event(self, ev: BlinkEvent) -> BlinkCommand | None:
        cfg = self.config
        cmd: BlinkCommand | None = None
        if ev.kind == "intentional":
            cmd = BlinkCommand(t=ev.t_end, kind="intentional")
        elif ev.kind == "blink":
            if (
                self._last_blink_t is not None
                and (ev.t_start - self._last_blink_t) < cfg.double_blink_max_gap_s
            ):
                cmd = BlinkCommand(t=ev.t_end, kind="double")
                self._last_blink_t = None
            else:
                self._last_blink_t = ev.t_end
                return None
        if cmd is not None:
            self.last_command = cmd
        return cmd

    def update_wink(
        self,
        t: float,
        openness_l: float | None,
        openness_r: float | None,
    ) -> BlinkCommand | None:
        cfg = self.config
        if not cfg.wink_enable:
            return None
        if openness_l is None or openness_r is None:
            self._wink_start = None
            self._wink_side = None
            return None
        side = None
        if openness_l < cfg.wink_closed_th and openness_r > cfg.wink_open_th:
            side = "wink_left"
        elif openness_r < cfg.wink_closed_th and openness_l > cfg.wink_open_th:
            side = "wink_right"
        if side is None:
            self._wink_start = None
            self._wink_side = None
            return None
        if self._wink_side != side:
            self._wink_side = side
            self._wink_start = t
            return None
        assert self._wink_start is not None
        dur = t - self._wink_start
        if cfg.wink_min_s <= dur <= cfg.wink_max_s:
            # fire once at min threshold, then lock until release
            cmd = BlinkCommand(t=t, kind=side)
            self.last_command = cmd
            self._wink_start = t + 10.0  # prevent re-fire until release
            return cmd
        return None
