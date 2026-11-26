"""Liveness challenge timeline: prepare → Lissajous follow → blink prompts (§13.2)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

from fusion.config import LivenessConfig


@dataclass
class BlinkPrompt:
    t: float  # relative to challenge start


@dataclass
class ChallengePlan:
    prepare_s: float
    follow_s: float
    total_s: float
    freq_x: float
    freq_y: float
    phase_x: float
    phase_y: float
    blink_prompts: list[BlinkPrompt] = field(default_factory=list)

    def target_xy(self, t: float) -> tuple[float, float] | None:
        """Normalized screen target during follow window; None otherwise."""
        t_follow0 = self.prepare_s
        t_follow1 = self.prepare_s + self.follow_s
        if t < t_follow0 or t > t_follow1:
            return None
        u = t - t_follow0
        # Lissajous in [0.2, 0.8]^2
        x = 0.5 + 0.3 * math.sin(2 * math.pi * self.freq_x * u + self.phase_x)
        y = 0.5 + 0.3 * math.sin(2 * math.pi * self.freq_y * u + self.phase_y)
        return x, y

    def phase_name(self, t: float) -> str:
        if t < self.prepare_s:
            return "prepare"
        if t < self.prepare_s + self.follow_s:
            return "follow"
        return "end"

    def active_blink_prompt(self, t: float, window_s: float = 1.5) -> BlinkPrompt | None:
        for p in self.blink_prompts:
            if 0 <= t - p.t <= window_s:
                return p
        return None


def make_challenge(
    config: LivenessConfig | None = None,
    *,
    rng: random.Random | None = None,
) -> ChallengePlan:
    cfg = config or LivenessConfig()
    rng = rng or random.Random()
    fx = rng.uniform(cfg.lissajous_f_min, cfg.lissajous_f_max)
    fy = rng.uniform(cfg.lissajous_f_min, cfg.lissajous_f_max)
    # keep frequencies distinct enough
    if abs(fx - fy) < 0.05:
        fy = min(cfg.lissajous_f_max, fx + 0.08)
    n_blink = rng.randint(cfg.n_blink_prompts_min, cfg.n_blink_prompts_max)
    # place blink prompts in follow+end window, avoiding first 0.5s of follow
    t0 = cfg.prepare_s + 0.5
    t1 = cfg.total_s - 1.0
    prompts: list[BlinkPrompt] = []
    if t1 > t0 and n_blink > 0:
        slots = sorted(rng.uniform(t0, t1) for _ in range(n_blink))
        # enforce ≥ 1.2 s gap
        cleaned: list[float] = []
        for s in slots:
            if not cleaned or s - cleaned[-1] >= 1.2:
                cleaned.append(s)
        prompts = [BlinkPrompt(t=s) for s in cleaned[:n_blink]]
    return ChallengePlan(
        prepare_s=cfg.prepare_s,
        follow_s=cfg.follow_s,
        total_s=cfg.total_s,
        freq_x=fx,
        freq_y=fy,
        phase_x=rng.uniform(0, 2 * math.pi),
        phase_y=rng.uniform(0, 2 * math.pi),
        blink_prompts=prompts,
    )


@dataclass
class ChallengeSample:
    t: float
    target_x: float | None
    target_y: float | None
    gaze_x: float | None  # proxy (screen or iris)
    gaze_y: float | None
    face_present: bool
    blink_start_t: float | None = None  # if a blink started this frame


@dataclass
class ChallengeRecorder:
    plan: ChallengePlan
    samples: list[ChallengeSample] = field(default_factory=list)
    blink_starts: list[float] = field(default_factory=list)

    def push(self, sample: ChallengeSample) -> None:
        self.samples.append(sample)
        if sample.blink_start_t is not None:
            self.blink_starts.append(sample.blink_start_t)

    def target_series(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ts, xs, ys = [], [], []
        for s in self.samples:
            if s.target_x is None or s.target_y is None:
                continue
            ts.append(s.t)
            xs.append(s.target_x)
            ys.append(s.target_y)
        return np.asarray(ts), np.asarray(xs), np.asarray(ys)

    def gaze_series(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ts, xs, ys = [], [], []
        for s in self.samples:
            if s.gaze_x is None or s.gaze_y is None:
                continue
            if s.target_x is None:
                continue  # only during follow
            ts.append(s.t)
            xs.append(s.gaze_x)
            ys.append(s.gaze_y)
        return np.asarray(ts), np.asarray(xs), np.asarray(ys)
