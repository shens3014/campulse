"""Session-level aggregation and CSV helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from eye.types import FrameEyeState, SessionSummary

CSV_COLUMNS = [
    "frame_idx",
    "t",
    "valid",
    "quality",
    "reasons",
    "yaw",
    "pitch",
    "roll",
    "ear",
    "openness",
    "blink_phase",
    "blink_completed",
    "long_closure",
    "iris_rel_x",
    "iris_rel_y",
    "direction",
    "screen_x",
    "screen_y",
    "pupil_ratio_l",
    "pupil_ratio_r",
    "event",
    "velocity_deg_s",
    # eye_summary_v1.1 extras (§5.1); face_center_norm intentionally omitted
    "openness_l",
    "openness_r",
    "canthal_px",
    "ipd_px",
    "mar",
    "face_roi_luma",
    "distance_cm",
]

SUMMARY_SCHEMA = "eye_summary_v1.1"

DISCLAIMER = "research prototype, not a medical device"


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        if v != v:  # NaN
            return ""
        return f"{v:.6g}"
    return str(v)


def frame_to_row(state: FrameEyeState) -> dict[str, str]:
    iris = state.gaze.iris_rel
    screen = state.gaze.screen_xy
    ex = state.extras
    return {
        "frame_idx": str(state.frame_idx),
        "t": _fmt(state.t),
        "valid": "1" if state.quality.valid else "0",
        "quality": _fmt(state.quality.score),
        "reasons": ";".join(state.quality.reasons),
        "yaw": _fmt(state.pose.yaw if state.pose.ok else None),
        "pitch": _fmt(state.pose.pitch if state.pose.ok else None),
        "roll": _fmt(state.pose.roll if state.pose.ok else None),
        "ear": _fmt(state.blink.ear),
        "openness": _fmt(state.blink.openness),
        "blink_phase": state.blink.phase,
        "blink_completed": _fmt(state.blink.blink_completed),
        "long_closure": _fmt(state.blink.long_closure),
        "iris_rel_x": _fmt(None if iris is None else iris[0]),
        "iris_rel_y": _fmt(None if iris is None else iris[1]),
        "direction": state.gaze.direction,
        "screen_x": _fmt(None if screen is None else screen[0]),
        "screen_y": _fmt(None if screen is None else screen[1]),
        "pupil_ratio_l": _fmt(state.pupil.ratio_l),
        "pupil_ratio_r": _fmt(state.pupil.ratio_r),
        "event": state.event.label,
        "velocity_deg_s": _fmt(state.event.velocity_deg_s),
        "openness_l": _fmt(None if ex is None else ex.openness_l),
        "openness_r": _fmt(None if ex is None else ex.openness_r),
        "canthal_px": _fmt(None if ex is None else ex.canthal_px),
        "ipd_px": _fmt(None if ex is None else ex.ipd_px),
        "mar": _fmt(None if ex is None else ex.mar),
        "face_roi_luma": _fmt(None if ex is None else ex.face_roi_luma),
        "distance_cm": _fmt(None if ex is None else ex.distance_cm),
    }


def write_frames_csv(path: Path | str, frames: Iterable[FrameEyeState]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for state in frames:
            writer.writerow(frame_to_row(state))
    return path


def build_summary(
    *,
    frames: list[FrameEyeState],
    subject_id: str,
    source: str,
    calibrated: bool,
    model_name: str | None,
    experimental: bool,
    blink_count: int,
    blink_durs: list[float],
    long_closures: int,
    pupil_median: float | None,
    fixation_count: int | None,
    saccade_count: int | None,
) -> SessionSummary:
    n = len(frames)
    if n == 0:
        return SessionSummary(
            schema=SUMMARY_SCHEMA,
            subject_id=subject_id,
            source=source,
            duration_s=0.0,
            fps_est=0.0,
            n_frames=0,
            valid_ratio=0.0,
            blink={
                "count": 0,
                "rate_per_min": 0.0,
                "mean_duration_s": None,
                "long_closures": 0,
                "perclos_p80": None,
            },
            direction_ratio={
                "center": 0.0,
                "left": 0.0,
                "right": 0.0,
                "up": 0.0,
                "down": 0.0,
                "unknown": 0.0,
            },
            gaze={"calibrated": calibrated, "model": model_name},
            experimental={
                "enabled": experimental,
                "pupil_ratio_median": pupil_median,
                "fixation_count": fixation_count if experimental else None,
                "saccade_count": saccade_count if experimental else None,
            },
            disclaimer=DISCLAIMER,
        )

    t0, t1 = frames[0].t, frames[-1].t
    duration = max(t1 - t0, 1e-6)
    valid_frames = [f for f in frames if f.quality.valid]
    valid_ratio = len(valid_frames) / n

    # Direction ratios: unknown over all frames; others over valid frames
    dir_counts = {"center": 0, "left": 0, "right": 0, "up": 0, "down": 0, "unknown": 0}
    for f in frames:
        d = f.gaze.direction
        if d == "unknown":
            dir_counts["unknown"] += 1
        elif f.quality.valid:
            dir_counts[d] = dir_counts.get(d, 0) + 1

    direction_ratio = {}
    n_valid = max(len(valid_frames), 1)
    for k, v in dir_counts.items():
        if k == "unknown":
            direction_ratio[k] = v / n
        else:
            direction_ratio[k] = v / n_valid

    last_perclos = None
    last_rate = None
    for f in reversed(frames):
        if f.blink.perclos is not None and last_perclos is None:
            last_perclos = f.blink.perclos
        if f.blink.blink_rate_per_min is not None and last_rate is None:
            last_rate = f.blink.blink_rate_per_min
        if last_perclos is not None and last_rate is not None:
            break

    mean_dur = float(sum(blink_durs) / len(blink_durs)) if blink_durs else None
    rate = last_rate if last_rate is not None else (60.0 * blink_count / max(duration, 1e-6))

    return SessionSummary(
        schema=SUMMARY_SCHEMA,
        subject_id=subject_id,
        source=source,
        duration_s=float(duration),
        fps_est=float(n / duration),
        n_frames=n,
        valid_ratio=float(valid_ratio),
        blink={
            "count": blink_count,
            "rate_per_min": float(rate) if rate is not None else 0.0,
            "mean_duration_s": mean_dur,
            "long_closures": long_closures,
            "perclos_p80": last_perclos,
        },
        direction_ratio=direction_ratio,
        gaze={"calibrated": calibrated, "model": model_name},
        experimental={
            "enabled": experimental,
            "pupil_ratio_median": pupil_median,
            "fixation_count": fixation_count if experimental else None,
            "saccade_count": saccade_count if experimental else None,
        },
        disclaimer=DISCLAIMER,
    )


def summary_to_dict(summary: SessionSummary) -> dict[str, Any]:
    return {
        "schema": summary.schema,
        "subject_id": summary.subject_id,
        "source": summary.source,
        "duration_s": summary.duration_s,
        "fps_est": summary.fps_est,
        "n_frames": summary.n_frames,
        "valid_ratio": summary.valid_ratio,
        "blink": summary.blink,
        "direction_ratio": summary.direction_ratio,
        "gaze": summary.gaze,
        "experimental": summary.experimental,
        "disclaimer": summary.disclaimer,
    }


def write_summary_json(path: Path | str, summary: SessionSummary) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary_to_dict(summary), indent=2))
    return path
