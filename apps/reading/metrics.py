"""Reading metrics: dwell, speed, regressions, mind-wander (§11.5–11.6)."""

from __future__ import annotations

from dataclasses import dataclass, field

from apps.reading.layout import ParagraphBox
from apps.reading.sweeps import ReturnSweep
from fusion.config import ReadingConfig


@dataclass
class ParagraphMetrics:
    index: int
    dwell_s: float = 0.0
    visits: int = 0
    n_sweeps: int = 0
    n_lines_layout: int = 0
    completion: float = 0.0  # sweeps+1 vs layout lines
    completed: bool = False


@dataclass
class MindWanderSegment:
    t_start: float
    t_end: float
    reason: str  # stale | away
    conf_boost: bool = False


@dataclass
class ReadingReport:
    paragraphs: list[ParagraphMetrics]
    wpm: float | None
    n_regressions: int
    n_skips: int
    n_sweeps: int
    mind_wander: list[MindWanderSegment] = field(default_factory=list)
    total_reading_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "paragraphs": [
                {
                    "index": p.index,
                    "dwell_s": p.dwell_s,
                    "visits": p.visits,
                    "n_sweeps": p.n_sweeps,
                    "n_lines_layout": p.n_lines_layout,
                    "completion": p.completion,
                    "completed": p.completed,
                }
                for p in self.paragraphs
            ],
            "wpm": self.wpm,
            "n_regressions": self.n_regressions,
            "n_skips": self.n_skips,
            "n_sweeps": self.n_sweeps,
            "total_reading_s": self.total_reading_s,
            "mind_wander": [
                {
                    "t_start": m.t_start,
                    "t_end": m.t_end,
                    "reason": m.reason,
                    "conf_boost": m.conf_boost,
                }
                for m in self.mind_wander
            ],
        }


def reading_metrics(
    path: list[int | None],
    obs_times: list[float],
    paragraphs: list[ParagraphBox],
    sweeps: list[ReturnSweep],
    *,
    config: ReadingConfig | None = None,
    blink_rates: list[tuple[float, float]] | None = None,
    iris_x_slope_ok: list[tuple[float, bool]] | None = None,
) -> ReadingReport:
    """Compute paragraph stats + mind-wander from Viterbi path."""
    cfg = config or ReadingConfig()
    k = len(paragraphs)
    dwell = [0.0] * k
    visits = [0] * k
    completed = [False] * k
    n_reg = 0
    n_skip = 0
    prev: int | None = None

    for i, state in enumerate(path):
        dt = 0.0
        if i + 1 < len(obs_times):
            dt = max(0.0, obs_times[i + 1] - obs_times[i])
        elif i > 0:
            dt = max(0.0, obs_times[i] - obs_times[i - 1])
        if state is not None and 0 <= state < k:
            dwell[state] += dt
            if prev is None or prev != state:
                visits[state] += 1
            if prev is not None:
                if state < prev:
                    n_reg += 1
                elif state > prev + 1:
                    n_skip += 1
                if state == prev + 1:
                    completed[prev] = True
        prev = state

    # sweeps per paragraph: attribute by nearest path state at sweep time
    sweeps_per = [0] * k
    for sw in sweeps:
        # find closest observation
        if not obs_times:
            break
        j = min(range(len(obs_times)), key=lambda ii: abs(obs_times[ii] - sw.t))
        st = path[j] if j < len(path) else None
        if st is not None and 0 <= st < k:
            sweeps_per[st] += 1

    para_metrics: list[ParagraphMetrics] = []
    finished_chars = 0
    finished_time = 0.0
    for i, p in enumerate(paragraphs):
        layout_lines = max(p.n_lines, 1)
        completion = min(1.0, (sweeps_per[i] + 1) / layout_lines)
        pm = ParagraphMetrics(
            index=i,
            dwell_s=dwell[i],
            visits=visits[i],
            n_sweeps=sweeps_per[i],
            n_lines_layout=p.n_lines,
            completion=completion,
            completed=completed[i],
        )
        para_metrics.append(pm)
        if completed[i]:
            finished_chars += p.n_chars
            finished_time += dwell[i]

    wpm = None
    if finished_time > 1.0 and finished_chars > 0:
        wpm = finished_chars / (finished_time / 60.0)

    total_s = sum(dwell)
    mw = _mind_wander(
        path,
        obs_times,
        sweeps,
        cfg,
        blink_rates=blink_rates,
        iris_x_slope_ok=iris_x_slope_ok,
    )
    return ReadingReport(
        paragraphs=para_metrics,
        wpm=wpm,
        n_regressions=n_reg,
        n_skips=n_skip,
        n_sweeps=len(sweeps),
        mind_wander=mw,
        total_reading_s=total_s,
    )


def _mind_wander(
    path: list[int | None],
    obs_times: list[float],
    sweeps: list[ReturnSweep],
    cfg: ReadingConfig,
    *,
    blink_rates: list[tuple[float, float]] | None,
    iris_x_slope_ok: list[tuple[float, bool]] | None,
) -> list[MindWanderSegment]:
    if not obs_times:
        return []
    sweep_ts = [s.t for s in sweeps]
    segments: list[MindWanderSegment] = []

    # Away stretches
    i = 0
    while i < len(path):
        if path[i] is not None:
            i += 1
            continue
        j = i
        while j < len(path) and path[j] is None:
            j += 1
        t0, t1 = obs_times[i], obs_times[min(j - 1, len(obs_times) - 1)]
        if t1 - t0 >= cfg.mind_wander_away_s:
            segments.append(MindWanderSegment(t0, t1, "away"))
        i = j

    # Stale: in text but no sweep and no +x drift for ≥ stale_s
    last_sweep = -1e9
    run_start: float | None = None
    for idx, st in enumerate(path):
        t = obs_times[idx]
        # update last sweep
        while sweep_ts and sweep_ts[0] <= t:
            last_sweep = sweep_ts.pop(0)
        in_text = st is not None
        slope_ok = True
        if iris_x_slope_ok:
            # nearest
            nearest = min(iris_x_slope_ok, key=lambda p: abs(p[0] - t))
            slope_ok = nearest[1]
        if in_text and (t - last_sweep) >= cfg.mind_wander_stale_s and not slope_ok:
            if run_start is None:
                run_start = t - cfg.mind_wander_stale_s
        else:
            if run_start is not None:
                segments.append(MindWanderSegment(run_start, t, "stale"))
                run_start = None
    if run_start is not None:
        segments.append(MindWanderSegment(run_start, obs_times[-1], "stale"))

    # Blink-rate confidence boost
    if blink_rates and segments:
        rates = [r for _, r in blink_rates if r is not None]
        if rates:
            import numpy as np

            med = float(np.median(rates))
            thr = med * cfg.blink_rate_mw_mult
            for seg in segments:
                local = [r for tt, r in blink_rates if seg.t_start <= tt <= seg.t_end]
                if local and float(np.mean(local)) >= thr:
                    seg.conf_boost = True

    return segments
