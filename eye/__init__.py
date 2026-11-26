"""Local eye-tracking / blink / coarse gaze helpers.

Research prototype only — not a medical device. All inference stays on-device.
"""

from eye.config import EyeConfig
from eye.tracker import EyeTracker

__all__ = ["EyeConfig", "EyeTracker"]
