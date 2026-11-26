"""Fusion layer: shared capture, timeline, and gated physiology.

Research prototype only — not a medical device. All inference stays on-device.
"""

from fusion.config import (
    FusionConfig,
    GatingConfig,
    FatigueConfig,
    HealthConfig,
    LoadConfig,
    AOIConfig,
    ReadingConfig,
    InteractConfig,
    LivenessConfig,
)
from fusion.capture import CaptureHub
from fusion.rppg_stream import RppgStream
from fusion.timeline import Timeline
from fusion.intervals import IntervalSet
from fusion.artifacts import artifact_intervals
from fusion.gated_hr import gated_hr, gated_hrv, GatedHRTracker
from fusion.motion import compute_motion
from fusion.windows import WindowFeatureEngine
from fusion.baseline import PersonalBaseline
from fusion.labels import LabelStore
from fusion.states.affect import AffectStateModel
from fusion.states.arousal import arousal_physio
from fusion.states.fatigue import FatigueModel
from fusion.states.load import LoadModel
from fusion.states.stress import StressContext, StressModel

__all__ = [
    "FusionConfig",
    "GatingConfig",
    "FatigueConfig",
    "HealthConfig",
    "LoadConfig",
    "AOIConfig",
    "ReadingConfig",
    "InteractConfig",
    "LivenessConfig",
    "CaptureHub",
    "RppgStream",
    "Timeline",
    "IntervalSet",
    "artifact_intervals",
    "gated_hr",
    "gated_hrv",
    "GatedHRTracker",
    "compute_motion",
    "WindowFeatureEngine",
    "PersonalBaseline",
    "LabelStore",
    "FatigueModel",
    "LoadModel",
    "AffectStateModel",
    "arousal_physio",
    "StressContext",
    "StressModel",
]
