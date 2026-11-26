"""Low blink-rate / partial-blink alerts (§8.1)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from fusion.config import HealthConfig


@dataclass
class BlinkHealthAlert:
    kind: str  # "low_blink" | "partial"
    t: float
    message: str
    blink_rate: float | None = None
    partial_ratio: float | None = None


class BlinkHealthMonitor:
    def __init__(self, config: HealthConfig | None = None):
        self.cfg = config or HealthConfig()
        self._events: deque[tuple[float, str]] = deque()  # (t_end, kind)
        self._baseline_rate: float | None = None
        self._last_alert_t: float | None = None

    def set_baseline_rate(self, rate: float | None) -> None:
        if rate is not None and rate > 0:
            self._baseline_rate = float(rate)

    def observe_blink(self, t_end: float, kind: str = "blink") -> None:
        self._events.append((t_end, kind))
        self._trim(t_end)

    def _trim(self, now: float) -> None:
        win = self.cfg.blink_window_s
        while self._events and now - self._events[0][0] > win:
            self._events.popleft()

    def update(self, now: float) -> BlinkHealthAlert | None:
        self._trim(now)
        # cooldown 2 min between alerts
        if self._last_alert_t is not None and now - self._last_alert_t < 120.0:
            return None
        win = self.cfg.blink_window_s
        if not self._events:
            # no blinks in window after enough time
            if self._last_alert_t is None and now < win:
                return None
            rate = 0.0
            partial_ratio = 0.0
        else:
            rate = 60.0 * len(self._events) / win
            partial = sum(1 for _, k in self._events if k == "partial")
            partial_ratio = partial / max(len(self._events), 1)

        thr = self.cfg.low_blink_rate_min
        if self._baseline_rate is not None:
            thr = max(thr, self.cfg.low_blink_baseline_frac * self._baseline_rate)

        if rate < thr and now >= win * 0.5:
            self._last_alert_t = now
            return BlinkHealthAlert(
                kind="low_blink",
                t=now,
                message="已经很久没怎么眨眼了，眨几下眼润一下",
                blink_rate=rate,
                partial_ratio=partial_ratio,
            )
        if (
            len(self._events) >= 5
            and partial_ratio > self.cfg.partial_blink_ratio_th
        ):
            self._last_alert_t = now
            return BlinkHealthAlert(
                kind="partial",
                t=now,
                message="部分眨眼偏多，试着做几次完整闭眼",
                blink_rate=rate,
                partial_ratio=partial_ratio,
            )
        return None
