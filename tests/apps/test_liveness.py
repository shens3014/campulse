"""A8 liveness check unit tests with synthetic signals (no camera)."""

from __future__ import annotations

import math
import random

import numpy as np

from apps.liveness.challenge import (
    ChallengePlan,
    ChallengeRecorder,
    ChallengeSample,
    make_challenge,
)
from apps.liveness.checks import evaluate_liveness, max_delayed_corr
from fusion.config import LivenessConfig


def test_make_challenge_has_follow_and_prompts():
    plan = make_challenge(LivenessConfig(), rng=random.Random(0))
    assert plan.follow_s > 0
    assert plan.total_s > plan.prepare_s + plan.follow_s - 1e-6
    xy = plan.target_xy(plan.prepare_s + 0.1)
    assert xy is not None
    assert 0.1 < xy[0] < 0.9


def _follow_recorder(noise: float = 0.02, delay_s: float = 0.1) -> ChallengeRecorder:
    cfg = LivenessConfig(prepare_s=1.0, follow_s=5.0, total_s=8.0)
    plan = ChallengePlan(
        prepare_s=1.0,
        follow_s=5.0,
        total_s=8.0,
        freq_x=0.25,
        freq_y=0.33,
        phase_x=0.0,
        phase_y=1.0,
        blink_prompts=[],
    )
    # add one blink prompt mid follow
    from apps.liveness.challenge import BlinkPrompt

    plan.blink_prompts = [BlinkPrompt(t=3.0)]
    rec = ChallengeRecorder(plan)
    fps = 30.0
    for i in range(int(cfg.total_s * fps)):
        t = i / fps
        tgt = plan.target_xy(t)
        if tgt is None:
            gx = gy = 0.5
        else:
            # delayed noisy tracking
            t_lag = max(0.0, t - delay_s)
            tgt_lag = plan.target_xy(t_lag) or tgt
            gx = tgt_lag[0] + noise * np.random.randn()
            gy = tgt_lag[1] + noise * np.random.randn()
        blink = None
        if 3.2 <= t <= 3.25:
            blink = t
        rec.push(
            ChallengeSample(
                t=t,
                target_x=None if tgt is None else tgt[0],
                target_y=None if tgt is None else tgt[1],
                gaze_x=gx,
                gaze_y=gy,
                face_present=True,
                blink_start_t=blink,
            )
        )
    return rec


def test_following_signal_passes():
    rec = _follow_recorder()
    result = evaluate_liveness(rec, hr=72.0, sqi=0.8, config=LivenessConfig())
    assert result.passed, result.reasons
    assert result.follow_corr_x is not None and result.follow_corr_x >= 0.6
    assert result.follow_corr_y is not None and result.follow_corr_y >= 0.6
    assert result.blink_ok == [True]


def test_static_signal_fails_follow():
    cfg = LivenessConfig(prepare_s=1.0, follow_s=5.0, total_s=7.0)
    plan = make_challenge(cfg, rng=random.Random(1))
    rec = ChallengeRecorder(plan)
    for i in range(int(7 * 30)):
        t = i / 30.0
        tgt = plan.target_xy(t)
        rec.push(
            ChallengeSample(
                t=t,
                target_x=None if tgt is None else tgt[0],
                target_y=None if tgt is None else tgt[1],
                gaze_x=0.5,
                gaze_y=0.5,
                face_present=True,
            )
        )
    result = evaluate_liveness(rec, hr=72.0, sqi=0.8, config=cfg)
    assert not result.passed
    assert any(r.startswith("follow_") for r in result.reasons)


def test_max_delayed_corr_finds_lag():
    t = np.linspace(0, 5, 150)
    target = np.sin(2 * math.pi * 0.3 * t)
    delay = 0.15
    gaze = np.sin(2 * math.pi * 0.3 * (t - delay))
    corr, d = max_delayed_corr(t, target, gaze, delay_max_s=0.3)
    assert corr > 0.95
    assert abs(d - delay) < 0.05
