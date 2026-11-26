"""Liveness decision rules (§13.3)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from apps.liveness.challenge import ChallengeRecorder
from fusion.config import LivenessConfig


@dataclass
class LivenessResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    follow_corr_x: float | None = None
    follow_corr_y: float | None = None
    follow_delay_s: float | None = None
    blink_ok: list[bool] = field(default_factory=list)
    hr: float | None = None
    sqi: float | None = None
    max_face_loss_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "reasons": self.reasons,
            "follow_corr_x": self.follow_corr_x,
            "follow_corr_y": self.follow_corr_y,
            "follow_delay_s": self.follow_delay_s,
            "blink_ok": self.blink_ok,
            "hr": self.hr,
            "sqi": self.sqi,
            "max_face_loss_s": self.max_face_loss_s,
        }


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    da = float(np.dot(a, a))
    db = float(np.dot(b, b))
    if da < 1e-12 or db < 1e-12:
        return float("nan")
    return float(np.dot(a, b) / math_sqrt(da * db))


def math_sqrt(x: float) -> float:
    return float(np.sqrt(x))


def max_delayed_corr(
    t: np.ndarray,
    target: np.ndarray,
    gaze: np.ndarray,
    *,
    delay_max_s: float,
    fps_hint: float = 30.0,
) -> tuple[float, float]:
    """Search delay in [0, delay_max]; return (best_corr, best_delay)."""
    if len(t) < 10:
        return float("nan"), 0.0
    # interpolate gaze onto target times with delay
    best_c, best_d = float("-inf"), 0.0
    n_steps = max(1, int(delay_max_s * fps_hint))
    for i in range(n_steps + 1):
        d = delay_max_s * i / n_steps
        # gaze at t+d ≈ response to target at t  → compare target(t) vs gaze(t+d)
        g = np.interp(t + d, t, gaze, left=np.nan, right=np.nan)
        mask = np.isfinite(g)
        if mask.sum() < 10:
            continue
        c = _pearson(target[mask], g[mask])
        if np.isfinite(c) and c > best_c:
            best_c, best_d = c, d
    if best_c == float("-inf"):
        return float("nan"), 0.0
    return best_c, best_d


def max_face_loss(samples_present: list[tuple[float, bool]]) -> float:
    if not samples_present:
        return 0.0
    max_loss = 0.0
    run_t0: float | None = None
    for t, present in samples_present:
        if not present:
            if run_t0 is None:
                run_t0 = t
        else:
            if run_t0 is not None:
                max_loss = max(max_loss, t - run_t0)
                run_t0 = None
    if run_t0 is not None:
        max_loss = max(max_loss, samples_present[-1][0] - run_t0)
    return max_loss


def evaluate_liveness(
    recorder: ChallengeRecorder,
    *,
    hr: float | None,
    sqi: float | None,
    config: LivenessConfig | None = None,
) -> LivenessResult:
    cfg = config or LivenessConfig()
    reasons: list[str] = []

    # Face consistency
    present_series = [(s.t, s.face_present) for s in recorder.samples]
    face_loss = max_face_loss(present_series)
    if face_loss > cfg.max_face_loss_s:
        reasons.append(f"face_loss:{face_loss:.2f}s")

    # Follow correlation
    tt, tx, ty = recorder.target_series()
    gt, gx, gy = recorder.gaze_series()
    corr_x = corr_y = delay = float("nan")
    if len(tt) >= 10 and len(gt) >= 10:
        # align by interpolating gaze onto target times
        gx_i = np.interp(tt, gt, gx)
        gy_i = np.interp(tt, gt, gy)
        corr_x, dx = max_delayed_corr(tt, tx, gx_i, delay_max_s=cfg.follow_delay_max_s)
        corr_y, dy = max_delayed_corr(tt, ty, gy_i, delay_max_s=cfg.follow_delay_max_s)
        delay = 0.5 * (dx + dy)
        if not (np.isfinite(corr_x) and corr_x >= cfg.follow_corr_th):
            reasons.append(f"follow_x:{corr_x}")
        if not (np.isfinite(corr_y) and corr_y >= cfg.follow_corr_th):
            reasons.append(f"follow_y:{corr_y}")
    else:
        reasons.append("follow_insufficient_samples")

    # Blink responses
    blink_ok: list[bool] = []
    for prompt in recorder.plan.blink_prompts:
        ok = any(
            cfg.blink_resp_min_s <= (bs - prompt.t) <= cfg.blink_resp_max_s
            for bs in recorder.blink_starts
        )
        blink_ok.append(ok)
        if not ok:
            reasons.append(f"blink_miss@{prompt.t:.2f}")
    if recorder.plan.blink_prompts and not any(blink_ok):
        # already recorded per-prompt; ensure at least noted
        pass

    # Pulse
    if sqi is None or sqi < cfg.sqi_th:
        reasons.append(f"sqi:{sqi}")
    if hr is None or not (cfg.hr_min <= hr <= cfg.hr_max):
        reasons.append(f"hr:{hr}")

    passed = len(reasons) == 0
    return LivenessResult(
        passed=passed,
        reasons=reasons,
        follow_corr_x=None if not np.isfinite(corr_x) else float(corr_x),
        follow_corr_y=None if not np.isfinite(corr_y) else float(corr_y),
        follow_delay_s=None if not np.isfinite(delay) else float(delay),
        blink_ok=blink_ok,
        hr=hr,
        sqi=sqi,
        max_face_loss_s=face_loss,
    )
