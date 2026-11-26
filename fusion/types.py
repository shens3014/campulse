"""Shared dataclasses for the fusion layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from eye.types import EyeExtras, FrameEyeState

EventKind = Literal[
    "blink",
    "label",
    "alert",
    "task",
    "exposure",
    "manual",
    "other",
]


@dataclass
class BvpChunk:
    """Incremental BVP samples on the session-relative timeline."""

    t: np.ndarray  # (N,) session-relative seconds
    bvp_raw: np.ndarray
    bvp_filtered: np.ndarray


@dataclass
class BvpSeries:
    t: np.ndarray
    bvp_raw: np.ndarray
    bvp_filtered: np.ndarray

    def __len__(self) -> int:
        return int(len(self.t))


@dataclass
class EyeSeries:
    frames: list[FrameEyeState] = field(default_factory=list)
    extras: list[EyeExtras | None] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.frames)


@dataclass
class TimelineEvent:
    t: float
    kind: EventKind
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class FeatureValue:
    value: float | None
    coverage: float


@dataclass
class WindowFeatures:
    """Multi-resolution feature snapshot at time t (end of windows)."""

    t: float
    values: dict[str, FeatureValue] = field(default_factory=dict)

    def get(self, name: str) -> float | None:
        fv = self.values.get(name)
        return None if fv is None else fv.value

    def coverage(self, name: str) -> float:
        fv = self.values.get(name)
        return 0.0 if fv is None else float(fv.coverage)

    def to_flat(self) -> dict[str, Any]:
        out: dict[str, Any] = {"t": self.t}
        for k, fv in self.values.items():
            out[k] = fv.value
            out[f"{k}_cov"] = fv.coverage
        return out


FatigueLevel = Literal["normal", "mild", "marked", "warming_up", "insufficient"]
LoadLabel = Literal[
    "focused",
    "high_load_engaged",
    "tense_distracted",
    "mind_wander",
    "away",
    "warming_up",
    "insufficient",
]


@dataclass
class StateEstimate:
    name: str
    value: float | None
    scale: Literal["z", "kss", "raw"]
    level: FatigueLevel | str
    confidence: float
    coverage: float
    contributors: list[tuple[str, float]] = field(default_factory=list)
    model: str = "rule_v1"


@dataclass
class LoadEstimate:
    """Two-dimensional engagement / load state (§9.1)."""

    engagement_z: float | None
    load_z: float | None
    label: LoadLabel
    engagement_conf: float
    load_conf: float
    coverage: float
    contributors_e: list[tuple[str, float]] = field(default_factory=list)
    contributors_l: list[tuple[str, float]] = field(default_factory=list)
    model: str = "rule_v1"
