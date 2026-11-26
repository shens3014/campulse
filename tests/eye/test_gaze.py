"""Gaze direction classification tests."""

from __future__ import annotations

from eye.config import EyeConfig
from eye.gaze import classify_direction


def test_center():
    cfg = EyeConfig(gaze_center_th=0.25)
    assert classify_direction(0.0, 0.0, cfg) == "center"
    assert classify_direction(0.1, 0.1, cfg) == "center"


def test_cardinal():
    cfg = EyeConfig(gaze_center_th=0.25)
    assert classify_direction(-0.5, 0.1, cfg) == "left"
    assert classify_direction(0.5, 0.1, cfg) == "right"
    assert classify_direction(0.1, -0.5, cfg) == "up"
    assert classify_direction(0.1, 0.5, cfg) == "down"


def test_hysteresis_holds_center():
    cfg = EyeConfig(gaze_center_th=0.25, gaze_hysteresis=0.05)
    # Just outside nominal center but previous was center → still center
    assert classify_direction(0.28, 0.0, cfg, prev="center") == "center"
    # From side, need to go deeper into center band
    assert classify_direction(0.22, 0.0, cfg, prev="right") == "right"
    assert classify_direction(0.10, 0.0, cfg, prev="right") == "center"
