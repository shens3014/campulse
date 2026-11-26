"""Blood-pressure estimation helpers on top of FacePhys rPPG.

Research prototype only — not a medical device. Requires per-user cuff
calibration; camera-only absolute BP is not reliable.
"""

from bp.features import (
    FEATURE_NAMES,
    FEATURE_NAMES_V2,
    extract_features_from_bvp,
    extract_features_from_session,
)
from bp.model import PersonalBPModel

__all__ = [
    "FEATURE_NAMES",
    "FEATURE_NAMES_V2",
    "PersonalBPModel",
    "extract_features_from_bvp",
    "extract_features_from_session",
]
