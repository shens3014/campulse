"""§2.2 error radius and auto AOI grid."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass
class AOIRect:
    """Axis-aligned AOI in image (or screen) pixel coordinates."""

    id: str
    x0: float
    y0: float
    x1: float
    y1: float
    label: str = ""

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    def min_side(self) -> float:
        return min(self.width, self.height)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "x0": self.x0,
            "y0": self.y0,
            "x1": self.x1,
            "y1": self.y1,
            "label": self.label,
        }


def error_radius_cm(theta_deg: float, distance_cm: float) -> float:
    """r = D tan(θ)."""
    return float(distance_cm) * math.tan(math.radians(float(theta_deg)))


def error_radius_px(
    theta_deg: float,
    distance_cm: float,
    screen_px: tuple[int, int],
    *,
    ppi: float = 110.0,
) -> float:
    """Error radius in pixels (using screen width scale)."""
    r_cm = error_radius_cm(theta_deg, distance_cm)
    px_per_cm = float(ppi) / 2.54
    return r_cm * px_per_cm


def screen_size_cm(
    screen_px: tuple[int, int], *, ppi: float = 110.0
) -> tuple[float, float]:
    px_per_cm = float(ppi) / 2.54
    return screen_px[0] / px_per_cm, screen_px[1] / px_per_cm


def max_grid(
    screen_cm: tuple[float, float],
    r_cm: float,
    *,
    min_side_mult: float = 2.0,
    max_cols: int = 5,
    max_rows: int = 4,
) -> tuple[int, int]:
    """Largest cols×rows where each cell side ≥ min_side_mult * r."""
    min_side = max(min_side_mult * r_cm, 1e-6)
    cols = max(1, min(max_cols, int(screen_cm[0] // min_side)))
    rows = max(1, min(max_rows, int(screen_cm[1] // min_side)))
    return cols, rows


def auto_grid(
    image_wh: tuple[int, int],
    r_px: float,
    *,
    min_side_mult: float = 2.0,
    margin_frac: float = 0.05,
    max_cols: int = 5,
    max_rows: int = 4,
) -> list[AOIRect]:
    """Uniform grid AOIs in image pixel coords (§2.2 / §10.4 --grid auto)."""
    w, h = float(image_wh[0]), float(image_wh[1])
    min_side = max(min_side_mult * r_px, 1.0)
    # Convert image size to "cm-equivalent" via r_px scale so max_grid works in px
    cols = max(1, min(max_cols, int(w // min_side)))
    rows = max(1, min(max_rows, int(h // min_side)))
    mx = margin_frac * w
    my = margin_frac * h
    usable_w = w - 2 * mx
    usable_h = h - 2 * my
    cell_w = usable_w / cols
    cell_h = usable_h / rows
    aois: list[AOIRect] = []
    for ry in range(rows):
        for cx in range(cols):
            x0 = mx + cx * cell_w
            y0 = my + ry * cell_h
            aois.append(
                AOIRect(
                    id=f"g{ry}_{cx}",
                    x0=x0,
                    y0=y0,
                    x1=x0 + cell_w,
                    y1=y0 + cell_h,
                    label=f"({cx},{ry})",
                )
            )
    return aois


def load_aoi_json(path: Path | str) -> list[AOIRect]:
    """Load AOI list from JSON: [{id,x0,y0,x1,y1,label?}, ...] or {aois:[...]}."""
    data = json.loads(Path(path).read_text())
    items = data["aois"] if isinstance(data, dict) and "aois" in data else data
    out: list[AOIRect] = []
    for i, raw in enumerate(items):
        out.append(
            AOIRect(
                id=str(raw.get("id", f"aoi_{i}")),
                x0=float(raw["x0"]),
                y0=float(raw["y0"]),
                x1=float(raw["x1"]),
                y1=float(raw["y1"]),
                label=str(raw.get("label", "")),
            )
        )
    return out


def warn_small_aois(
    aois: list[AOIRect], r_px: float, *, min_side_mult: float = 2.0
) -> list[str]:
    thr = min_side_mult * r_px
    return [a.id for a in aois if a.min_side() < thr]
