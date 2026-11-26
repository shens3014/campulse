"""One Euro Filter for gaze display smoothing."""

from __future__ import annotations

import math


class OneEuroFilter:
    """Speed-adaptive low-pass filter (Casiez et al.)."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.01,
        d_cutoff: float = 1.0,
    ):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None
        self._frozen: bool = False

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None
        self._frozen = False

    def freeze(self) -> None:
        self._frozen = True

    def filter(self, x: float, t: float) -> float:
        if self._frozen or self._x_prev is None or self._t_prev is None:
            self._x_prev = float(x)
            self._t_prev = float(t)
            self._dx_prev = 0.0
            self._frozen = False
            return float(x)

        dt = max(float(t) - self._t_prev, 1e-6)
        dx = (float(x) - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * float(x) + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = float(t)
        return x_hat


class Vec2OneEuro:
    """Independent One Euro filters for (x, y)."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0):
        self.fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self.fy = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()

    def freeze(self) -> None:
        self.fx.freeze()
        self.fy.freeze()

    def filter(self, xy: tuple[float, float], t: float) -> tuple[float, float]:
        return self.fx.filter(xy[0], t), self.fy.filter(xy[1], t)
