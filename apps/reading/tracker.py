"""Paragraph HMM: online forward filter + offline Viterbi (§11.4)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from apps.reading.layout import ParagraphBox
from apps.reading.sweeps import ReturnSweep
from fusion.config import ReadingConfig


def _gauss_logpdf(x: float, mu: float, sigma: float) -> float:
    if sigma <= 1e-9:
        return 0.0 if abs(x - mu) < 1e-6 else -1e6
    z = (x - mu) / sigma
    return -0.5 * z * z - math.log(sigma) - 0.5 * math.log(2.0 * math.pi)


@dataclass
class ParagraphTracker:
    paragraphs: list[ParagraphBox]
    text_x0: float
    text_x1: float
    r_px: float
    config: ReadingConfig = field(default_factory=ReadingConfig)
    log_alpha: np.ndarray | None = None
    current: int | None = None  # None = away (∅)
    _t_last: float | None = None

    def __post_init__(self) -> None:
        k = len(self.paragraphs)
        # states 0..k-1 paragraphs, k = away
        self.n_states = k + 1
        self.log_alpha = np.full(self.n_states, -np.inf)
        if k > 0:
            self.log_alpha[:k] = -math.log(k)
        else:
            self.log_alpha[0] = 0.0
        self.current = 0 if k > 0 else None

    @property
    def away_idx(self) -> int:
        return len(self.paragraphs)

    def _emit_log(self, x: float, y: float) -> np.ndarray:
        k = len(self.paragraphs)
        out = np.full(self.n_states, -np.inf)
        sigma = max(self.r_px, 1.0)
        outside_x = x < self.text_x0 or x > self.text_x1
        y0 = self.paragraphs[0].y0 if k else y
        y1 = self.paragraphs[-1].y1 if k else y
        far_y = k > 0 and (y < y0 - 2 * sigma or y > y1 + 2 * sigma)
        for i, p in enumerate(self.paragraphs):
            # Soft box: distance to vertical span (0 inside)
            if p.y0 <= y <= p.y1:
                dy = 0.0
            else:
                dy = min(abs(y - p.y0), abs(y - p.y1))
            out[i] = _gauss_logpdf(dy, 0.0, sigma)
            if outside_x:
                out[i] -= 3.0
        # Away: strong only when clearly off the text region
        if outside_x or far_y:
            out[k] = 0.0
        else:
            # Inside column: away is a weak sink (less likely than any in-box para)
            out[k] = _gauss_logpdf(3.0 * sigma, 0.0, sigma)  # ≈ far tail
        return out

    def _trans_log(self, sweep_boost: bool = False) -> np.ndarray:
        cfg = self.config
        k = len(self.paragraphs)
        n = self.n_states
        T = np.full((n, n), -np.inf)
        for i in range(k):
            # stay / next / back / skip / away
            stay = cfg.p_stay
            nxt = cfg.p_next
            back = cfg.p_back
            skip = cfg.p_skip
            away = cfg.p_away
            if sweep_boost:
                stay *= 1.2
                nxt *= 1.5
            mass = stay + nxt + back + skip + away
            T[i, i] = math.log(stay / mass)
            if i + 1 < k:
                T[i, i + 1] = math.log(nxt / mass)
            # back to any earlier
            earlier = list(range(i))
            if earlier:
                each = (back / mass) / len(earlier)
                for j in earlier:
                    T[i, j] = math.log(max(each, 1e-12))
            # skip ≥1 ahead
            ahead = list(range(i + 2, k))
            if ahead:
                each = (skip / mass) / len(ahead)
                for j in ahead:
                    T[i, j] = math.log(max(each, 1e-12))
            T[i, k] = math.log(away / mass)
        # away transitions
        if k > 0:
            T[k, k] = math.log(0.9)
            for j in range(k):
                T[k, j] = math.log(0.1 / k)
        else:
            T[0, 0] = 0.0
        return T

    def update(
        self,
        t: float,
        x: float,
        y: float,
        *,
        sweep: ReturnSweep | None = None,
    ) -> int | None:
        """Forward filter step; returns current MAP paragraph index or None (away)."""
        cfg = self.config
        if self._t_last is not None and (t - self._t_last) < cfg.hmm_step_s * 0.5:
            return self.current
        self._t_last = t
        emit = self._emit_log(x, y)
        T = self._trans_log(sweep_boost=sweep is not None)
        assert self.log_alpha is not None
        new_alpha = np.full(self.n_states, -np.inf)
        for j in range(self.n_states):
            incoming = self.log_alpha + T[:, j]
            new_alpha[j] = float(np.max(incoming)) + emit[j]
        # normalize
        m = float(np.max(new_alpha))
        if np.isfinite(m):
            new_alpha -= m
        self.log_alpha = new_alpha
        best = int(np.argmax(new_alpha))
        self.current = None if best == self.away_idx else best
        return self.current


def viterbi_path(
    observations: list[tuple[float, float, float]],  # t, x, y
    paragraphs: list[ParagraphBox],
    *,
    text_x0: float,
    text_x1: float,
    r_px: float,
    config: ReadingConfig | None = None,
    sweep_times: list[float] | None = None,
) -> list[int | None]:
    """Offline Viterbi; returns paragraph index or None per observation."""
    cfg = config or ReadingConfig()
    if not observations:
        return []
    tracker = ParagraphTracker(
        paragraphs=paragraphs,
        text_x0=text_x0,
        text_x1=text_x1,
        r_px=r_px,
        config=cfg,
    )
    k = len(paragraphs)
    n = tracker.n_states
    Tsteps = len(observations)
    emit_all = []
    for t, x, y in observations:
        emit_all.append(tracker._emit_log(x, y))
    sweep_set = set(sweep_times or [])

    delta = np.full((Tsteps, n), -np.inf)
    psi = np.zeros((Tsteps, n), dtype=int)
    delta[0] = emit_all[0]
    if k > 0:
        delta[0, :k] -= math.log(k)

    for t in range(1, Tsteps):
        boost = any(abs(observations[t][0] - st) < cfg.hmm_step_s for st in sweep_set)
        Trans = tracker._trans_log(sweep_boost=boost)
        for j in range(n):
            scores = delta[t - 1] + Trans[:, j]
            psi[t, j] = int(np.argmax(scores))
            delta[t, j] = float(np.max(scores)) + emit_all[t][j]

    path_idx = [0] * Tsteps
    path_idx[-1] = int(np.argmax(delta[-1]))
    for t in range(Tsteps - 2, -1, -1):
        path_idx[t] = psi[t + 1, path_idx[t + 1]]
    return [None if i == tracker.away_idx else i for i in path_idx]
