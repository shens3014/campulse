"""Shared dataclasses for the eye pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Direction = Literal["left", "right", "up", "down", "center", "unknown"]
BlinkPhase = Literal["open", "closing", "closed", "opening"]
BlinkKind = Literal["blink", "partial", "long_closure", "intentional"]
EventLabel = Literal["fixation", "saccade", "unknown"]
PoseSource = Literal["mediapipe", "pnp"]


@dataclass
class LandmarkFrame:
    face_present: bool
    points: np.ndarray  # (478, 3) pixel x,y + relative z; empty if no face
    transform: np.ndarray | None  # (4, 4) or None
    image_size: tuple[int, int]  # (w, h)
    blendshapes: np.ndarray | None = None  # (52,) MediaPipe scores; None if disabled


@dataclass
class HeadPose:
    yaw: float
    pitch: float
    roll: float
    source: PoseSource
    ok: bool


@dataclass
class QualityState:
    score: float
    valid: bool
    reasons: list[str] = field(default_factory=list)
    face_roi_luma: float | None = None


@dataclass
class BlinkEvent:
    t_start: float
    t_end: float
    duration_s: float
    min_openness: float
    closing_s: float
    opening_s: float
    kind: BlinkKind


@dataclass
class BlinkState:
    ear: float | None = None
    openness: float | None = None
    phase: BlinkPhase = "open"
    blink_completed: bool = False
    last_blink_duration_s: float | None = None
    long_closure: bool = False
    blink_rate_per_min: float | None = None
    perclos: float | None = None
    last_event: BlinkEvent | None = None


@dataclass
class EyeExtras:
    """Derived quantities alongside FrameEyeState (eye_summary_v1.1)."""

    openness_l: float | None = None
    openness_r: float | None = None
    canthal_px: float | None = None
    ipd_px: float | None = None
    mar: float | None = None
    face_center_norm: tuple[float, float] | None = None  # in-memory only; not written to CSV
    face_roi_luma: float | None = None
    distance_cm: float | None = None


@dataclass
class GazeState:
    iris_rel: tuple[float, float] | None = None
    direction: Direction = "unknown"
    screen_xy: tuple[float, float] | None = None
    angle_deg: tuple[float, float] | None = None


@dataclass
class PupilState:
    ratio_l: float | None = None
    ratio_r: float | None = None
    ok: bool = False


@dataclass
class EventState:
    label: EventLabel = "unknown"
    velocity_deg_s: float | None = None


@dataclass
class FrameEyeState:
    t: float
    frame_idx: int
    quality: QualityState
    pose: HeadPose
    blink: BlinkState
    gaze: GazeState
    pupil: PupilState
    event: EventState
    extras: EyeExtras | None = None


@dataclass
class SessionSummary:
    schema: str
    subject_id: str
    source: str
    duration_s: float
    fps_est: float
    n_frames: int
    valid_ratio: float
    blink: dict
    direction_ratio: dict
    gaze: dict
    experimental: dict
    disclaimer: str
