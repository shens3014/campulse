"""A11: time for gated HR / RMSSD to return after a marked stressor ends.

Research prototype. A number of seconds is not a fitness or autonomic score.
The reference window is the 60 s before the stressor started, not the last
60 s of the stressor itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from fusion.config import RecoveryConfig

RecoveryStatus = Literal["returned", "not_returned", "rejected", "pending", "truncated", "no_event"]


@dataclass
class RecoveryPoint:
    t: float
    hr: float | None = None
    rmssd: float | None = None
    hr_cov: float = 0.0
    rmssd_cov: float = 0.0
    speech_ratio: float | None = None
    motion_ratio: float | None = None


@dataclass
class RecoveryEstimate:
    event_t: float
    hr_return_s: float | None
    rmssd_return_s: float | None
    hr_pre: float | None
    status: RecoveryStatus
    coverage: float
    reasons: list[str] = field(default_factory=list)
    model: str = "recovery_v1"

    def csv_fields(self) -> dict[str, object]:
        return {
            "hr_return_s": self.hr_return_s,
            "rmssd_return_s": self.rmssd_return_s,
            "recovery_status": self.status,
        }


def _finite(value: float | None) -> bool:
    return value is not None and bool(np.isfinite(value))


def _median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=float)))


def _band(values: list[float], floor: float) -> float:
    arr = np.asarray(values, dtype=float)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return float(max(floor, 0.5 * 1.4826 * mad))


def _mean_present(points: list[RecoveryPoint], name: str) -> float | None:
    vals = [getattr(p, name) for p in points if _finite(getattr(p, name))]
    if not vals:
        return None
    return float(np.mean(vals))


def _held(
    points: list[RecoveryPoint],
    t0: float,
    hold_s: float,
    step_s: float,
    present,
    in_band,
) -> bool:
    """Every present sample in the hold must sit in band, and they must span the hold."""
    window = [p for p in points if t0 <= p.t <= t0 + hold_s + 1e-6]
    samples = [p for p in window if present(p)]
    if len(samples) < 2:
        return False
    if samples[-1].t - samples[0].t < hold_s - step_s - 1e-6:
        return False
    return all(in_band(p) for p in samples)


def recovery_from_series(
    points: list[RecoveryPoint],
    *,
    event_t: float,
    ref_end: float,
    now: float | None = None,
    config: RecoveryConfig | None = None,
) -> RecoveryEstimate:
    """Measure return after `event_t` toward the level in `[ref_end - pre_s, ref_end)`."""
    cfg = config or RecoveryConfig()
    series = sorted(points, key=lambda p: p.t)
    if now is None:
        now = series[-1].t if series else event_t
    reasons: list[str] = []

    ref = [p for p in series if ref_end - cfg.pre_s <= p.t < ref_end]
    hr_ref = [p.hr for p in ref if _finite(p.hr) and p.hr_cov >= cfg.hr_cov_min]
    rmssd_ref = [p.rmssd for p in ref if _finite(p.rmssd) and p.rmssd_cov >= cfg.hr_cov_min]
    hr_pre = _median(hr_ref) if len(hr_ref) >= cfg.min_pre_points else None
    if hr_pre is None:
        reasons.append("pre_hr_short")
    hr_band = _band(hr_ref, cfg.hr_band_bpm) if hr_pre is not None else None
    rmssd_pre = _median(rmssd_ref) if len(rmssd_ref) >= cfg.min_pre_points else None
    rmssd_band = _band(rmssd_ref, cfg.rmssd_band_floor) if rmssd_pre is not None else None

    horizon_end = event_t + cfg.horizon_s
    observed_until = min(now, horizon_end)
    rec = [p for p in series if event_t <= p.t <= observed_until + 1e-6]
    speech = _mean_present(rec, "speech_ratio")
    motion = _mean_present(rec, "motion_ratio")
    if speech is not None and speech > cfg.max_speech_ratio:
        reasons.append("speech")
    if motion is not None and motion > cfg.max_motion_ratio:
        reasons.append("motion")

    hr_valid = [p for p in rec if _finite(p.hr) and p.hr_cov >= cfg.hr_cov_min]
    coverage = (len(hr_valid) / len(rec)) if rec else 0.0
    horizon_done = now + 1e-6 >= horizon_end
    if rec and coverage < cfg.min_coverage and (
        len(rec) >= cfg.min_points_for_coverage or horizon_done
    ):
        reasons.append("low_coverage")

    if any(r in reasons for r in ("speech", "motion", "low_coverage", "pre_hr_short")):
        return RecoveryEstimate(
            event_t=event_t,
            hr_return_s=None,
            rmssd_return_s=None,
            hr_pre=hr_pre,
            status="rejected",
            coverage=coverage,
            reasons=reasons,
        )

    hr_return: float | None = None
    if hr_pre is not None and hr_band is not None:
        def hr_present(p: RecoveryPoint) -> bool:
            return _finite(p.hr) and p.hr_cov >= cfg.hr_cov_min

        def hr_in_band(p: RecoveryPoint) -> bool:
            return abs(float(p.hr) - hr_pre) <= hr_band

        for p in hr_valid:
            if p.t + cfg.hold_s > now + 1e-6 or p.t > horizon_end + 1e-6:
                break
            if _held(series, p.t, cfg.hold_s, cfg.step_s, hr_present, hr_in_band):
                hr_return = p.t - event_t
                break

    rmssd_return: float | None = None
    during = [p.rmssd for p in series if ref_end <= p.t < event_t and _finite(p.rmssd) and p.rmssd_cov >= cfg.hr_cov_min]
    if rmssd_pre is not None and rmssd_band is not None and len(during) >= 3:
        if _median(during) >= rmssd_pre - rmssd_band:
            reasons.append("rmssd_not_depressed")
        else:
            def rmssd_present(p: RecoveryPoint) -> bool:
                return _finite(p.rmssd) and p.rmssd_cov >= cfg.hr_cov_min

            def rmssd_in_band(p: RecoveryPoint) -> bool:
                return float(p.rmssd) >= rmssd_pre - rmssd_band

            rmssd_valid = [p for p in rec if rmssd_present(p)]
            for p in rmssd_valid:
                if p.t + cfg.hold_s > now + 1e-6 or p.t > horizon_end + 1e-6:
                    break
                if _held(series, p.t, cfg.hold_s, cfg.step_s, rmssd_present, rmssd_in_band):
                    rmssd_return = p.t - event_t
                    break

    if hr_return is not None:
        status: RecoveryStatus = "returned"
    elif not horizon_done:
        status = "pending"
    else:
        status = "not_returned"
        reasons.append("not_returned")

    return RecoveryEstimate(
        event_t=event_t,
        hr_return_s=hr_return,
        rmssd_return_s=rmssd_return,
        hr_pre=hr_pre,
        status=status,
        coverage=coverage,
        reasons=reasons,
    )


def recovery_panel_text(est: RecoveryEstimate | None) -> str:
    if est is None or est.status == "no_event":
        return "按 r 标记休息开始"
    note = ""
    if "rmssd_not_depressed" in est.reasons:
        note = " · 这段里 RMSSD 没有明显下降"
    if est.status == "pending":
        return "观察回落中" + note
    if est.status == "returned" and est.hr_return_s is not None:
        return f"心率用了约 {est.hr_return_s:.0f} 秒回到开始前" + note
    if est.status == "not_returned":
        return "3 分钟内尚未回到事件前" + note
    if est.status == "truncated":
        return "上一段被新标记打断"
    if "speech" in est.reasons:
        return "这段在说话，回落不算数"
    if "motion" in est.reasons:
        return "晃动太大，回落不算数"
    if "low_coverage" in est.reasons:
        return "信号不够，没有回落时间"
    if "pre_hr_short" in est.reasons:
        return "开始前的对照太短"
    return "这次没有算出回落"


class RecoveryTracker:
    """Keeps recent window points and one open recovery episode."""

    def __init__(self, config: RecoveryConfig | None = None):
        self.cfg = config or RecoveryConfig()
        self.points: list[RecoveryPoint] = []
        self.event_t: float | None = None
        self.ref_end: float | None = None
        self.estimate: RecoveryEstimate | None = None
        self._published = False

    def add(self, point: RecoveryPoint) -> None:
        self.points.append(point)
        self._refresh(point.t)

    def mark(self, event_t: float, ref_end: float) -> None:
        """Start observing recovery at event_t against the window ending at ref_end."""
        if self.estimate is not None and self.estimate.status == "pending":
            self.estimate.status = "truncated"
            self._published = False
        self.event_t = event_t
        self.ref_end = ref_end
        self._published = False
        self.estimate = None
        self._refresh(event_t)

    def mark_rest_key(self, event_t: float) -> None:
        """Keypress: skip the last `pre_s` (still the stressor) and use the minute before that."""
        self.mark(event_t, ref_end=event_t - self.cfg.pre_s)

    def publish_fields(self) -> dict[str, object] | None:
        if self.estimate is None or self.estimate.status == "pending":
            return None
        if self._published:
            return None
        self._published = True
        return self.estimate.csv_fields()

    def _refresh(self, now: float) -> None:
        if self.event_t is None or self.ref_end is None:
            return
        if self.estimate is not None and self.estimate.status not in ("pending",):
            return
        self.estimate = recovery_from_series(
            self.points,
            event_t=self.event_t,
            ref_end=self.ref_end,
            now=now,
            config=self.cfg,
        )
