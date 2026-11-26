"""Auto-scroll, away-pause, optional display sleep (§12.3)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field

from fusion.config import InteractConfig


@dataclass
class ScrollEvent:
    t: float
    direction: str  # up | down
    amount_frac: float = 1.0 / 3.0


@dataclass
class AutoScroller:
    """Gaze-driven scroll for in-app content (normalized y in content box)."""

    config: InteractConfig = field(default_factory=InteractConfig)
    _bottom_since: float | None = None
    _top_since: float | None = None
    content_y0: float = 0.0
    content_y1: float = 1.0  # normalized

    def update(self, t: float, y_norm: float) -> ScrollEvent | None:
        cfg = self.config
        h = max(self.content_y1 - self.content_y0, 1e-6)
        rel = (y_norm - self.content_y0) / h
        if rel >= 1.0 - cfg.scroll_bottom_frac:
            if self._bottom_since is None:
                self._bottom_since = t
            elif t - self._bottom_since >= cfg.scroll_down_s:
                self._bottom_since = None
                self._top_since = None
                return ScrollEvent(t=t, direction="down")
            self._top_since = None
            return None
        if rel <= cfg.scroll_top_frac:
            if self._top_since is None:
                self._top_since = t
            elif t - self._top_since >= cfg.scroll_up_s:
                self._top_since = None
                self._bottom_since = None
                return ScrollEvent(t=t, direction="up")
            self._bottom_since = None
            return None
        self._bottom_since = None
        self._top_since = None
        return None


@dataclass
class AwayPause:
    config: InteractConfig = field(default_factory=InteractConfig)
    paused: bool = False
    _away_since: float | None = None
    _present_since: float | None = None

    def update(self, t: float, *, face_present: bool, onscreen: bool) -> bool:
        """Returns paused state after update."""
        cfg = self.config
        present = face_present and onscreen
        if not present:
            self._present_since = None
            if self._away_since is None:
                self._away_since = t
            elif t - self._away_since >= cfg.away_pause_s:
                self.paused = True
        else:
            self._away_since = None
            if self.paused:
                if self._present_since is None:
                    self._present_since = t
                elif t - self._present_since >= cfg.return_resume_s:
                    self.paused = False
                    self._present_since = None
            else:
                self._present_since = None
        return self.paused


def maybe_sleep_display(
    t: float,
    *,
    face_present: bool,
    enabled: bool,
    no_face_since: float | None,
    config: InteractConfig | None = None,
) -> tuple[float | None, bool]:
    """If enabled and no face for sleep_no_face_s, run pmset displaysleepnow.

    Returns (updated no_face_since, fired).
    """
    if not enabled:
        return None, False
    cfg = config or InteractConfig()
    if face_present:
        return None, False
    if no_face_since is None:
        return t, False
    if t - no_face_since >= cfg.sleep_no_face_s:
        try:
            subprocess.run(
                ["pmset", "displaysleepnow"],
                check=False,
                capture_output=True,
            )
        except Exception:
            pass
        return t, True
    return no_face_since, False
