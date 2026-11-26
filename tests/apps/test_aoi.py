"""A5 AOI grid / I-DT / metrics unit tests (no camera)."""

from __future__ import annotations

import numpy as np

from apps.aoi.fixations import Fixation, GazeSample, idt_fixations
from apps.aoi.grid import AOIRect, auto_grid, error_radius_cm, error_radius_px, max_grid
from apps.aoi.metrics import aoi_metrics


def test_error_radius_and_grid_5deg():
    # §2.2 table: 5° at 55 cm → r≈4.8 cm → 3×2 on 30.4×19.7
    r = error_radius_cm(5.0, 55.0)
    assert 4.5 < r < 5.1
    cols, rows = max_grid((30.4, 19.7), r)
    assert cols == 3 and rows == 2


def test_auto_grid_cells_meet_2r():
    r_px = 50.0
    aois = auto_grid((800, 600), r_px, min_side_mult=2.0, margin_frac=0.0)
    assert len(aois) >= 1
    for a in aois:
        assert a.min_side() >= 2.0 * r_px - 1e-6


def test_idt_clusters_stable_point():
    # 1 s at (100,100) then jump to (400,400) for 1 s @ 30 fps
    samples: list[GazeSample] = []
    for i in range(30):
        samples.append(GazeSample(t=i / 30.0, x=100 + np.random.randn() * 2, y=100 + np.random.randn() * 2))
    for i in range(30):
        samples.append(
            GazeSample(t=1.0 + i / 30.0, x=400 + np.random.randn() * 2, y=400 + np.random.randn() * 2)
        )
    # blink in the middle of first fixation — should not split
    samples[10].eyes_closed = True
    samples[11].eyes_closed = True
    fixes = idt_fixations(samples, dispersion_px=40.0, min_duration_s=0.2)
    assert len(fixes) == 2
    assert abs(fixes[0].x - 100) < 15
    assert abs(fixes[1].x - 400) < 15
    assert fixes[0].duration_s >= 0.7


def test_aoi_dwell_ttff_transitions():
    aois = [
        AOIRect("a", 0, 0, 100, 100),
        AOIRect("b", 200, 0, 300, 100),
    ]
    fixes = [
        Fixation(0.0, 0.5, 50, 50, 10),
        Fixation(0.6, 1.0, 250, 50, 10),
        Fixation(1.1, 1.4, 50, 50, 8),
    ]
    rep = aoi_metrics(fixes, aois, t0=0.0)
    assert abs(rep.stats[0].dwell_s - 0.8) < 1e-6
    assert abs(rep.stats[1].dwell_s - 0.4) < 1e-6
    assert rep.stats[0].ttff_s == 0.0
    assert abs(rep.stats[1].ttff_s - 0.6) < 1e-6
    assert rep.stats[0].visits == 2
    assert rep.stats[1].visits == 1
    assert rep.transitions[0][1] == 1
    assert rep.transitions[1][0] == 1
    assert rep.unvisited == []


def test_error_radius_px_positive():
    r = error_radius_px(5.0, 55.0, (1920, 1080))
    assert r > 50
