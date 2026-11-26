"""A7 gaze interaction."""

from apps.interact.dwell import DwellTarget, DwellClicker, make_targets
from apps.interact.blink_commands import BlinkCommandDetector, BlinkCommand
from apps.interact.actions import AutoScroller, AwayPause, maybe_sleep_display

__all__ = [
    "AutoScroller",
    "AwayPause",
    "BlinkCommand",
    "BlinkCommandDetector",
    "DwellClicker",
    "DwellTarget",
    "make_targets",
    "maybe_sleep_display",
]
