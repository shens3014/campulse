"""Iris-relative gaze features and coarse five-way direction."""

from __future__ import annotations

from collections import Counter, deque

import numpy as np

from eye.config import EyeConfig
from eye.landmarks import (
    EYE_CORNERS_L,
    EYE_CORNERS_R,
    IRIS_CENTER_L,
    IRIS_CENTER_R,
    LID_L,
    LID_R,
)
from eye.types import Direction, GazeState, HeadPose


# Legacy binocular features (gaze_ridge_v1)
FEATURE_NAMES_V1 = [
    "ix",
    "iy",
    "yaw",
    "pitch",
    "ix2",
    "iy2",
    "ixiy",
    "ix_yaw",
    "iy_pitch",
]

# Per-eye features (gaze_ridge_v2, §5.4 C3)
FEATURE_NAMES = [
    "ix_l",
    "iy_l",
    "ix_r",
    "iy_r",
    "yaw",
    "pitch",
    "ix_l2",
    "iy_l2",
    "ix_r2",
    "iy_r2",
    "ix_l_iy_l",
    "ix_r_iy_r",
    "ix_mean_yaw",
    "iy_mean_pitch",
]


def _eye_iris_rel(points: np.ndarray, corners: tuple[int, int], lids: tuple[int, int], iris: int) -> tuple[float, float] | None:
    if points.shape[0] <= max(corners + lids + (iris,)):
        return None
    outer = points[corners[0], :2]
    inner = points[corners[1], :2]
    mid = 0.5 * (outer + inner)
    x_axis = inner - outer
    half_w = 0.5 * float(np.linalg.norm(x_axis))
    if half_w < 1e-3:
        return None
    x_hat = x_axis / (2.0 * half_w)

    upper = points[lids[0], :2]
    lower = points[lids[1], :2]
    half_h = 0.5 * float(np.linalg.norm(upper - lower))
    if half_h < 1e-3:
        return None
    # y positive downward in image coords
    y_hat = np.array([-x_hat[1], x_hat[0]], dtype=float)
    # Ensure y_hat points roughly downward
    if y_hat[1] < 0:
        y_hat = -y_hat

    iris_c = points[iris, :2]
    delta = iris_c - mid
    ix = float(np.dot(delta, x_hat) / half_w)
    iy = float(np.dot(delta, y_hat) / half_h)
    return ix, iy


def iris_rel_each(
    points: np.ndarray,
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Return (left, right) iris-relative coords in each eye's orbital frame."""
    r = _eye_iris_rel(points, EYE_CORNERS_R, LID_R, IRIS_CENTER_R)
    l = _eye_iris_rel(points, EYE_CORNERS_L, LID_L, IRIS_CENTER_L)
    return l, r


def iris_rel_both(points: np.ndarray) -> tuple[float, float] | None:
    l, r = iris_rel_each(points)
    if r is None and l is None:
        return None
    if r is None:
        return l
    if l is None:
        return r
    return 0.5 * (r[0] + l[0]), 0.5 * (r[1] + l[1])


def gaze_feature_vector_v1(
    iris_rel: tuple[float, float],
    yaw: float,
    pitch: float,
) -> np.ndarray:
    ix, iy = iris_rel
    return np.array(
        [
            ix,
            iy,
            yaw,
            pitch,
            ix * ix,
            iy * iy,
            ix * iy,
            ix * yaw,
            iy * pitch,
        ],
        dtype=float,
    )


def gaze_feature_vector(
    iris_l: tuple[float, float] | None,
    iris_r: tuple[float, float] | None,
    yaw: float,
    pitch: float,
) -> np.ndarray:
    """Per-eye feature row (v2). Missing eye falls back to the other eye."""
    if iris_l is None and iris_r is None:
        raise ValueError("Need at least one eye iris_rel")
    if iris_l is None:
        iris_l = iris_r  # type: ignore[assignment]
    if iris_r is None:
        iris_r = iris_l  # type: ignore[assignment]
    assert iris_l is not None and iris_r is not None
    ixl, iyl = iris_l
    ixr, iyr = iris_r
    ixm = 0.5 * (ixl + ixr)
    iym = 0.5 * (iyl + iyr)
    return np.array(
        [
            ixl,
            iyl,
            ixr,
            iyr,
            yaw,
            pitch,
            ixl * ixl,
            iyl * iyl,
            ixr * ixr,
            iyr * iyr,
            ixl * iyl,
            ixr * iyr,
            ixm * yaw,
            iym * pitch,
        ],
        dtype=float,
    )


# Back-compat alias used by older call sites that pass averaged iris
def gaze_feature_vector_from_mean(
    iris_rel: tuple[float, float],
    yaw: float,
    pitch: float,
) -> np.ndarray:
    return gaze_feature_vector(iris_rel, iris_rel, yaw, pitch)


def compensate(iris_rel: tuple[float, float], pose: HeadPose, config: EyeConfig) -> tuple[float, float]:
    gx = iris_rel[0] + config.gaze_yaw_comp * pose.yaw
    gy = iris_rel[1] + config.gaze_pitch_comp * pose.pitch
    return gx, gy


def classify_direction(
    gx: float,
    gy: float,
    config: EyeConfig,
    prev: Direction = "unknown",
) -> Direction:
    c = config.gaze_center_th
    h = config.gaze_hysteresis
    # Hysteresis: if previously center, use tighter exit; if previously side, require deeper return
    if prev == "center":
        center_lim = c + h
    elif prev in ("left", "right", "up", "down"):
        center_lim = c - h
    else:
        center_lim = c

    if max(abs(gx), abs(gy)) < center_lim:
        return "center"
    if abs(gx) >= abs(gy):
        return "left" if gx < 0 else "right"
    return "up" if gy < 0 else "down"


class GazeEstimator:
    def __init__(self, config: EyeConfig | None = None):
        self.config = config or EyeConfig()
        self._vote: deque[tuple[float, Direction]] = deque()
        self._prev: Direction = "unknown"

    def reset(self) -> None:
        self._vote.clear()
        self._prev = "unknown"

    def update(
        self,
        *,
        t: float,
        points: np.ndarray | None,
        pose: HeadPose,
        eyes_open: bool,
        valid: bool,
        screen_xy: tuple[float, float] | None = None,
        angle_deg: tuple[float, float] | None = None,
        smooth_iris: tuple[float, float] | None = None,
    ) -> GazeState:
        if not valid or points is None or not eyes_open or not pose.ok:
            self._prev = "unknown"
            return GazeState(
                iris_rel=None,
                direction="unknown",
                screen_xy=None,
                angle_deg=None,
            )

        raw = iris_rel_both(points)
        if raw is None:
            self._prev = "unknown"
            return GazeState(direction="unknown")

        iris = smooth_iris if smooth_iris is not None else raw
        gx, gy = compensate(iris, pose, self.config)
        direction = classify_direction(gx, gy, self.config, self._prev)

        self._vote.append((t, direction))
        while self._vote and t - self._vote[0][0] > self.config.direction_vote_window_s:
            self._vote.popleft()
        if self._vote:
            counts = Counter(d for _, d in self._vote)
            direction = counts.most_common(1)[0][0]

        self._prev = direction
        return GazeState(
            iris_rel=raw,
            direction=direction,
            screen_xy=screen_xy,
            angle_deg=angle_deg,
        )
