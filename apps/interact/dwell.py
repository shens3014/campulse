"""Dwell-click targets with hysteresis (§12.1)."""

from __future__ import annotations

from dataclasses import dataclass, field

from apps.aoi.grid import error_radius_px, max_grid, screen_size_cm
from fusion.config import InteractConfig


@dataclass
class DwellTarget:
    id: str
    x0: float
    y0: float
    x1: float
    y1: float
    label: str = ""

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    def expanded(self, frac: float) -> tuple[float, float, float, float]:
        w = self.x1 - self.x0
        h = self.y1 - self.y0
        dx, dy = w * frac, h * frac
        return self.x0 - dx, self.y0 - dy, self.x1 + dx, self.y1 + dy

    def contains_exp(self, x: float, y: float, frac: float) -> bool:
        x0, y0, x1, y1 = self.expanded(frac)
        return x0 <= x <= x1 and y0 <= y <= y1


def make_targets(
    screen_px: tuple[int, int],
    *,
    theta_deg: float,
    distance_cm: float,
    config: InteractConfig | None = None,
    ppi: float = 110.0,
) -> list[DwellTarget]:
    """Build large button grid from §2.2, capped at max_grid×max_grid with gaps."""
    cfg = config or InteractConfig()
    r_px = error_radius_px(theta_deg, distance_cm, screen_px, ppi=ppi)
    screen_cm = screen_size_cm(screen_px, ppi=ppi)
    r_cm = r_px * 2.54 / ppi
    # cell must fit target + gap: use min side ≥ 2r, gap ≥ 0.5r → effective ≥ 2.5r spacing
    cols, rows = max_grid(screen_cm, r_cm, min_side_mult=2.0 + cfg.gap_mult)
    cols = min(cols, cfg.max_grid)
    rows = min(rows, cfg.max_grid)
    sw, sh = float(screen_px[0]), float(screen_px[1])
    gap = cfg.gap_mult * r_px
    # usable area with outer margin = gap
    margin = gap
    usable_w = sw - 2 * margin
    usable_h = sh - 2 * margin
    cell_w = (usable_w - (cols - 1) * gap) / cols
    cell_h = (usable_h - (rows - 1) * gap) / rows
    targets: list[DwellTarget] = []
    for ry in range(rows):
        for cx in range(cols):
            x0 = margin + cx * (cell_w + gap)
            y0 = margin + ry * (cell_h + gap)
            tid = f"t{ry}_{cx}"
            targets.append(
                DwellTarget(
                    id=tid,
                    x0=x0,
                    y0=y0,
                    x1=x0 + cell_w,
                    y1=y0 + cell_h,
                    label=tid,
                )
            )
    return targets


@dataclass
class DwellEvent:
    t: float
    target_id: str
    dwell_s: float


@dataclass
class DwellClicker:
    targets: list[DwellTarget]
    config: InteractConfig = field(default_factory=InteractConfig)
    active_id: str | None = None
    progress_s: float = 0.0
    _leave_since: float | None = None
    _cooldown_until: float = -1e9
    last_event: DwellEvent | None = None

    def update(
        self,
        t: float,
        x: float,
        y: float,
        *,
        eyes_closed: bool = False,
    ) -> DwellEvent | None:
        cfg = self.config
        if t < self._cooldown_until:
            self.active_id = None
            self.progress_s = 0.0
            self._leave_since = None
            return None

        # Which target under enter / leave thresholds
        hit_enter: str | None = None
        for tgt in self.targets:
            if tgt.contains_exp(x, y, cfg.enter_expand):
                hit_enter = tgt.id
                break

        if self.active_id is None:
            if hit_enter is not None:
                self.active_id = hit_enter
                self.progress_s = 0.0
                self._leave_since = None
            return None

        # Active target: check leave hysteresis
        active = next(t_ for t_ in self.targets if t_.id == self.active_id)
        inside_leave = active.contains_exp(x, y, cfg.leave_expand)
        if not inside_leave:
            if self._leave_since is None:
                self._leave_since = t
            elif t - self._leave_since >= cfg.leave_confirm_s:
                self.active_id = None
                self.progress_s = 0.0
                self._leave_since = None
            return None
        self._leave_since = None

        # Switched to another target via enter zone
        if hit_enter is not None and hit_enter != self.active_id:
            self.active_id = hit_enter
            self.progress_s = 0.0
            return None

        if eyes_closed:
            # freeze timer, do not reset
            return None

        # Approximate dt from progress increments — caller should pass roughly frame-spaced
        # We accumulate externally via last_t
        return None

    def tick(self, t: float, dt: float, x: float, y: float, *, eyes_closed: bool = False) -> DwellEvent | None:
        """Advance dwell by dt seconds (preferred API)."""
        cfg = self.config
        if t < self._cooldown_until:
            self.active_id = None
            self.progress_s = 0.0
            return None

        hit_enter: str | None = None
        for tgt in self.targets:
            if tgt.contains_exp(x, y, cfg.enter_expand):
                hit_enter = tgt.id
                break

        if self.active_id is None:
            if hit_enter is not None:
                self.active_id = hit_enter
                self.progress_s = 0.0
                self._leave_since = None
            return None

        active = next(t_ for t_ in self.targets if t_.id == self.active_id)
        inside_leave = active.contains_exp(x, y, cfg.leave_expand)
        if not inside_leave:
            if self._leave_since is None:
                self._leave_since = t
            elif t - self._leave_since >= cfg.leave_confirm_s:
                self.active_id = None
                self.progress_s = 0.0
                self._leave_since = None
            return None
        self._leave_since = None

        if hit_enter is not None and hit_enter != self.active_id:
            self.active_id = hit_enter
            self.progress_s = 0.0
            return None

        if eyes_closed:
            return None

        self.progress_s += max(0.0, dt)
        if self.progress_s >= cfg.dwell_s:
            ev = DwellEvent(t=t, target_id=self.active_id, dwell_s=self.progress_s)
            self.last_event = ev
            self.active_id = None
            self.progress_s = 0.0
            self._cooldown_until = t + cfg.cooldown_s
            return ev
        return None

    def progress_ratio(self) -> float:
        if self.active_id is None:
            return 0.0
        return min(1.0, self.progress_s / max(self.config.dwell_s, 1e-6))
