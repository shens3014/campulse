"""Shared dataclasses for the affect pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

EventKind = Literal[
    "smile",
    "duchenne_smile",
    "frown",
    "brow_raise",
    "lip_press",
    "nose_wrinkle",
    "sad_brow",
]

AffectLabel = Literal[
    "pleasant_activated",
    "pleasant_calm",
    "unpleasant_activated",
    "unpleasant_calm",
    "pleasant",
    "unpleasant",
    "activated",
    "calm",
    "neutral",
    "away",
    "warming_up",
    "insufficient",
    "talking",
    "fatigued",
]


@dataclass
class AUFrame:
    raw: np.ndarray | None = None  # (17,)
    act: np.ndarray | None = None  # (17,) [0, 1]
    region_valid: dict[str, bool] = field(
        default_factory=lambda: {"upper": False, "lower": False}
    )
    smile_asym: float | None = None
    # Left/right components for AU12 (and optionally AU14) when available
    smile_l: float | None = None
    smile_r: float | None = None


@dataclass
class ExpressionEvent:
    kind: EventKind
    t_start: float
    t_apex: float
    t_end: float
    peak: float
    asym: float | None = None
    speech_overlap: float = 0.0
    subtype: str | None = None  # frown: effort|neg; smile: duchenne|social
    sustained: bool = False
    low_confidence: bool = False


@dataclass
class AffectFrame:
    t: float
    frame_idx: int
    valid: bool
    reasons: list[str] = field(default_factory=list)
    au: AUFrame = field(default_factory=AUFrame)
    expr_valence: float | None = None
    expr_valence_upper: float | None = None
    facial_activity: float | None = None
    proto: dict[str, float] | None = None
    cls: dict[str, Any] | None = None
    event_completed: ExpressionEvent | None = None
    speech: bool = False
    yawn: bool = False


@dataclass
class AffectEstimate:
    valence_z: float | None
    arousal_z: float | None
    label: AffectLabel
    confidence: float
    coverage: float
    contributors_v: list[tuple[str, float]] = field(default_factory=list)
    contributors_a: list[tuple[str, float]] = field(default_factory=list)
    model: str = "rule_v1"
    display_valence: float | None = None
    display_arousal: float | None = None


@dataclass
class AffectContext:
    """Situational inputs for state estimation (§7.3)."""

    fatigue_level: str | None = None
    engagement_z: float | None = None
    load_label: str | None = None
    task_segment: str | None = None
    face_present: bool = True
    experimental: bool = False
