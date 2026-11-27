"""Load eye / BVP series from session CSVs for offline gating."""

from __future__ import annotations

import csv
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from eye.types import (
    BlinkState,
    EventState,
    EyeExtras,
    FrameEyeState,
    GazeState,
    HeadPose,
    PupilState,
    QualityState,
)
from fusion.types import BvpChunk, BvpSeries, EyeSeries


def _f(row: dict, key: str) -> float | None:
    v = row.get(key, "")
    if v is None or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def load_eye_frames_csv(path: Path | str) -> EyeSeries:
    path = Path(path)
    frames: list[FrameEyeState] = []
    extras: list[EyeExtras | None] = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            t = _f(row, "t") or 0.0
            valid = row.get("valid", "1") in ("1", "true", "True")
            reasons = [r for r in (row.get("reasons") or "").split(";") if r]
            quality = QualityState(
                score=_f(row, "quality") or 0.0,
                valid=valid,
                reasons=reasons,
                face_roi_luma=_f(row, "face_roi_luma"),
            )
            yaw = _f(row, "yaw")
            pitch = _f(row, "pitch")
            roll = _f(row, "roll")
            pose_ok = yaw is not None and pitch is not None
            pose = HeadPose(
                yaw=yaw or 0.0,
                pitch=pitch or 0.0,
                roll=roll or 0.0,
                source="mediapipe",
                ok=pose_ok,
            )
            iris_x, iris_y = _f(row, "iris_rel_x"), _f(row, "iris_rel_y")
            iris = None if iris_x is None or iris_y is None else (iris_x, iris_y)
            sx, sy = _f(row, "screen_x"), _f(row, "screen_y")
            screen = None if sx is None or sy is None else (sx, sy)
            blink = BlinkState(
                ear=_f(row, "ear"),
                openness=_f(row, "openness"),
                phase=row.get("blink_phase") or "open",  # type: ignore[arg-type]
                blink_completed=row.get("blink_completed", "0") in ("1", "true", "True"),
                long_closure=row.get("long_closure", "0") in ("1", "true", "True"),
            )
            gaze = GazeState(
                iris_rel=iris,
                direction=row.get("direction") or "unknown",  # type: ignore[arg-type]
                screen_xy=screen,
            )
            event = EventState(
                label=row.get("event") or "unknown",  # type: ignore[arg-type]
                velocity_deg_s=_f(row, "velocity_deg_s"),
            )
            ex = EyeExtras(
                openness_l=_f(row, "openness_l"),
                openness_r=_f(row, "openness_r"),
                canthal_px=_f(row, "canthal_px"),
                ipd_px=_f(row, "ipd_px"),
                mar=_f(row, "mar"),
                face_roi_luma=_f(row, "face_roi_luma"),
                distance_cm=_f(row, "distance_cm"),
            )
            # Reconstruct a proxy face_center_norm from nothing — leave None
            state = FrameEyeState(
                t=t,
                frame_idx=int(_f(row, "frame_idx") or i),
                quality=quality,
                pose=pose,
                blink=blink,
                gaze=gaze,
                pupil=PupilState(
                    ratio_l=_f(row, "pupil_ratio_l"),
                    ratio_r=_f(row, "pupil_ratio_r"),
                ),
                event=event,
                extras=ex,
            )
            frames.append(state)
            extras.append(ex)
    return EyeSeries(frames=frames, extras=extras)


def load_bvp_csv(path: Path | str) -> BvpSeries:
    path = Path(path)
    ts, raw, filt = [], [], []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        for i, row in enumerate(reader):
            t = row.get("t") or row.get("timestamp") or ""
            try:
                ts.append(float(t) if t != "" else i / 30.0)
            except ValueError:
                ts.append(i / 30.0)
            b = row.get("bvp_raw") or row.get("bvp") or ""
            bf = row.get("bvp_filtered") or b
            try:
                raw.append(float(b))
            except ValueError:
                continue
            try:
                filt.append(float(bf))
            except ValueError:
                filt.append(raw[-1])
    return BvpSeries(
        t=np.asarray(ts[: len(raw)], dtype=float),
        bvp_raw=np.asarray(raw, dtype=float),
        bvp_filtered=np.asarray(filt[: len(raw)], dtype=float),
    )


def windows_for_labels(path: Path, label_times: Iterable[float]) -> Iterator[dict[str, str] | None]:
    """Find the last CSV row in the 60-second window ending at each label."""
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    times = [float(row["t"]) for row in rows]
    if all(a <= b for a, b in zip(times, times[1:])):
        for t in label_times:
            i = bisect_right(times, t) - 1
            yield rows[i] if i >= 0 and t - 60.0 <= times[i] <= t else None
    else:
        # Older or edited files can be unordered. Retain the last match in file order.
        for t in label_times:
            i = next((i for i in range(len(rows) - 1, -1, -1) if t - 60.0 <= times[i] <= t), -1)
            yield rows[i] if i >= 0 else None


@contextmanager
def bvp_csv_writer(path: Path | None) -> Iterator[Callable[[BvpChunk], None]]:
    """Append session-relative samples as they are pulled from the model."""
    with ExitStack() as stack:
        writer = None

        def append(chunk: BvpChunk) -> None:
            nonlocal writer
            if path is None:
                return
            for t, raw, filtered in zip(chunk.t, chunk.bvp_raw, chunk.bvp_filtered):
                if t < 0:
                    continue
                if writer is None:
                    handle = stack.enter_context(path.open("w", newline=""))
                    writer = csv.writer(handle)
                    writer.writerow(["t", "bvp_raw", "bvp_filtered"])
                writer.writerow([f"{t:.6f}", f"{raw:.8g}", f"{filtered:.8g}"])

        yield append


def write_hr_windows_csv(path: Path | str, rows: list[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "t",
        "hr_raw",
        "sqi_raw",
        "hr_gated",
        "sqi_gated",
        "coverage",
        "method",
        "rmssd",
        "sdnn",
        "n_clean_ibi",
    ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in cols})
    return path
