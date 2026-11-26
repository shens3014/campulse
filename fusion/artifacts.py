"""Eye / motion → artifact IntervalSet (§6.3)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from eye.types import BlinkEvent, FrameEyeState
from fusion.config import FusionConfig, GatingConfig
from fusion.intervals import IntervalSet
from fusion.motion import MotionSeries, compute_motion
from fusion.types import EyeSeries, TimelineEvent


@dataclass
class LabeledInterval:
    start: float
    end: float
    rules: frozenset[str]

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"bad interval [{self.start}, {self.end})")


@dataclass
class ArtifactReport:
    mask: IntervalSet
    labeled: list[LabeledInterval]
    by_rule: dict[str, IntervalSet]

    def coverage(self, t0: float, t1: float) -> float:
        return self.mask.coverage(t0, t1)

    def artifact_ratio(self, t0: float, t1: float) -> float:
        return self.coverage(t0, t1)


def _run_lengths(flags: np.ndarray, t: np.ndarray) -> list[tuple[float, float]]:
    """Convert boolean flags per sample into [start, end) using mid-sample edges."""
    out: list[tuple[float, float]] = []
    n = len(flags)
    if n == 0:
        return out
    i = 0
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i + 1
        while j < n and flags[j]:
            j += 1
        t0 = float(t[i])
        if j < n:
            t1 = float(t[j])
        elif n >= 2:
            t1 = float(t[-1] + max(t[-1] - t[-2], 1e-3))
        else:
            t1 = float(t[0] + 1e-3)
        if t1 > t0:
            out.append((t0, t1))
        i = j
    return out


def _dilate_set(intervals: list[tuple[float, float]], pre: float, post: float) -> IntervalSet:
    return IntervalSet(intervals).dilate(pre, post)


def _blink_intervals_from_events(events: Iterable[BlinkEvent | TimelineEvent]) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    blinks: list[tuple[float, float]] = []
    longs: list[tuple[float, float]] = []
    for ev in events:
        if isinstance(ev, BlinkEvent):
            seg = (ev.t_start, ev.t_end)
            if ev.kind in ("blink", "partial"):
                blinks.append(seg)
            else:
                longs.append(seg)
        elif isinstance(ev, TimelineEvent) and ev.kind == "blink":
            t_start = float(ev.payload.get("t_start", ev.t))
            t_end = float(ev.payload.get("t_end", ev.t))
            kind = str(ev.payload.get("kind", "blink"))
            if t_end <= t_start:
                t_end = t_start + float(ev.payload.get("duration_s", 0.15))
            if kind in ("blink", "partial"):
                blinks.append((t_start, t_end))
            else:
                longs.append((t_start, t_end))
    return blinks, longs


def _blink_intervals_from_frames(frames: list[FrameEyeState]) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Fallback: reconstruct from phase / completed flags when no BlinkEvent list."""
    blinks: list[tuple[float, float]] = []
    longs: list[tuple[float, float]] = []
    close_t: float | None = None
    in_long = False
    for f in frames:
        phase = f.blink.phase
        if phase in ("closing", "closed", "opening") and close_t is None:
            close_t = f.t
        if f.blink.long_closure:
            in_long = True
        if f.blink.blink_completed and close_t is not None:
            blinks.append((close_t, f.t))
            close_t = None
            in_long = False
        elif phase == "open" and close_t is not None and in_long:
            longs.append((close_t, f.t))
            close_t = None
            in_long = False
        elif phase == "open":
            close_t = None
            in_long = False
    return blinks, longs


def artifact_intervals(
    eye: list[FrameEyeState] | EyeSeries,
    motion: MotionSeries | None = None,
    *,
    config: FusionConfig | GatingConfig | None = None,
    blink_events: Iterable[BlinkEvent | TimelineEvent] | None = None,
    timeline_events: Iterable[TimelineEvent] | None = None,
    rppg_no_face_intervals: list[tuple[float, float]] | None = None,
) -> ArtifactReport:
    if isinstance(config, FusionConfig):
        cfg = config.gating
    else:
        cfg = config or GatingConfig()

    if isinstance(eye, EyeSeries):
        frames = eye.frames
    else:
        frames = eye

    if motion is None:
        motion = compute_motion(frames, cfg)

    by_rule: dict[str, IntervalSet] = {}
    labeled_raw: list[LabeledInterval] = []

    def add(rule: str, intervals: list[tuple[float, float]], pre: float, post: float, enabled: bool) -> None:
        if not enabled:
            by_rule[rule] = IntervalSet()
            return
        s = _dilate_set(intervals, pre, post)
        by_rule[rule] = s
        for it in s:
            labeled_raw.append(LabeledInterval(it.start, it.end, frozenset({rule})))

    # Blink / long closure
    if blink_events is not None:
        blinks, longs = _blink_intervals_from_events(blink_events)
    else:
        blinks, longs = _blink_intervals_from_frames(frames)
    add("blink", blinks, cfg.blink_pre_s, cfg.blink_post_s, cfg.enable_blink)
    add(
        "long_closure",
        longs,
        cfg.long_closure_pre_s,
        cfg.long_closure_post_s,
        cfg.enable_long_closure,
    )

    # Quality invalid
    q_flags = ~motion.valid
    add(
        "quality",
        _run_lengths(q_flags, motion.t),
        cfg.quality_pre_s,
        cfg.quality_post_s,
        cfg.enable_quality,
    )

    # Head rotation
    add(
        "head_rotation",
        _run_lengths(motion.omega_deg_s > cfg.head_omega_deg_s, motion.t),
        cfg.head_rotation_pre_s,
        cfg.head_rotation_post_s,
        cfg.enable_head_rotation,
    )

    # Face translation
    add(
        "face_translation",
        _run_lengths(motion.face_speed_canthal_s > cfg.face_speed_canthal_per_s, motion.t),
        cfg.face_translation_pre_s,
        cfg.face_translation_post_s,
        cfg.enable_face_translation,
    )

    # Eye movement: saccade label or iris speed
    saccade = np.array([lab == "saccade" for lab in motion.event_label], dtype=bool)
    eye_move = saccade | (motion.iris_speed > cfg.iris_speed_th)
    add(
        "eye_movement",
        _run_lengths(eye_move, motion.t),
        cfg.eye_movement_pre_s,
        cfg.eye_movement_post_s,
        cfg.enable_eye_movement,
    )

    # Speech via MAR std
    add(
        "speech",
        _run_lengths(motion.mar_std_1s > cfg.mar_std_th, motion.t),
        cfg.speech_pre_s,
        cfg.speech_post_s,
        cfg.enable_speech,
    )

    # Exposure jumps from luma series and/or timeline events
    expo_flags = np.zeros(len(motion.t), dtype=bool)
    luma = motion.face_roi_luma
    for i in range(1, len(luma)):
        if np.isfinite(luma[i]) and np.isfinite(luma[i - 1]):
            if abs(luma[i] - luma[i - 1]) > cfg.exposure_jump_gray:
                expo_flags[i] = True
    expo_iv = _run_lengths(expo_flags, motion.t)
    if timeline_events is not None:
        for ev in timeline_events:
            if ev.kind == "exposure":
                expo_iv.append((ev.t, ev.t + 1e-3))
    add(
        "exposure",
        expo_iv,
        cfg.exposure_pre_s,
        cfg.exposure_post_s,
        cfg.enable_exposure,
    )

    add(
        "rppg_no_face",
        list(rppg_no_face_intervals or []),
        cfg.rppg_no_face_pre_s,
        cfg.rppg_no_face_post_s,
        cfg.enable_rppg_no_face,
    )

    # Merge labeled overlaps (union rules)
    labeled = _merge_labeled(labeled_raw)
    mask = IntervalSet([(x.start, x.end) for x in labeled])
    return ArtifactReport(mask=mask, labeled=labeled, by_rule=by_rule)


def _merge_labeled(items: list[LabeledInterval]) -> list[LabeledInterval]:
    if not items:
        return []
    items = sorted(items, key=lambda x: (x.start, x.end))
    out = [LabeledInterval(items[0].start, items[0].end, frozenset(items[0].rules))]
    for it in items[1:]:
        last = out[-1]
        if it.start <= last.end:
            out[-1] = LabeledInterval(
                last.start,
                max(last.end, it.end),
                frozenset(last.rules | it.rules),
            )
        else:
            out.append(LabeledInterval(it.start, it.end, frozenset(it.rules)))
    return out


def write_mask_csv(path: Path | str, report: ArtifactReport) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start", "end", "rules"])
        for it in report.labeled:
            w.writerow([f"{it.start:.6f}", f"{it.end:.6f}", ";".join(sorted(it.rules))])
    return path


def read_mask_csv(path: Path | str) -> ArtifactReport:
    path = Path(path)
    labeled: list[LabeledInterval] = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rules = frozenset(r for r in row.get("rules", "").split(";") if r)
            labeled.append(
                LabeledInterval(float(row["start"]), float(row["end"]), rules or frozenset({"unknown"}))
            )
    buckets: dict[str, list[tuple[float, float]]] = {}
    for it in labeled:
        for r in it.rules:
            buckets.setdefault(r, []).append((it.start, it.end))
    by_rule = {r: IntervalSet(v) for r, v in buckets.items()}
    mask = IntervalSet([(x.start, x.end) for x in labeled])
    return ArtifactReport(mask=mask, labeled=labeled, by_rule=by_rule)
