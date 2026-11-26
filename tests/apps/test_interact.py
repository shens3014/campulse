"""A7 dwell / blink-command / scroll unit tests (no camera)."""

from __future__ import annotations

from apps.interact.actions import AutoScroller, AwayPause
from apps.interact.blink_commands import BlinkCommandDetector
from apps.interact.dwell import DwellClicker, DwellTarget, make_targets
from eye.types import BlinkEvent
from fusion.config import InteractConfig


def test_make_targets_respects_max_grid():
    targets = make_targets(
        (1920, 1080), theta_deg=5.0, distance_cm=55.0, config=InteractConfig(max_grid=3)
    )
    assert 1 <= len(targets) <= 9


def test_dwell_triggers_after_threshold():
    cfg = InteractConfig(dwell_s=0.5, cooldown_s=1.0, leave_confirm_s=0.15)
    tgt = DwellTarget("a", 100, 100, 300, 300)
    clicker = DwellClicker([tgt], cfg)
    # approach center
    ev = None
    t = 0.0
    for _ in range(20):
        ev = clicker.tick(t, 0.05, 200, 200, eyes_closed=False) or ev
        t += 0.05
    assert ev is not None
    assert ev.target_id == "a"
    assert ev.dwell_s >= 0.5


def test_dwell_freezes_on_blink_and_cooldown():
    cfg = InteractConfig(dwell_s=0.4, cooldown_s=1.0)
    tgt = DwellTarget("a", 0, 0, 100, 100)
    clicker = DwellClicker([tgt], cfg)
    t = 0.0
    for _ in range(4):
        clicker.tick(t, 0.05, 50, 50, eyes_closed=False)
        t += 0.05
    # blink freeze
    for _ in range(10):
        assert clicker.tick(t, 0.05, 50, 50, eyes_closed=True) is None
        t += 0.05
    assert clicker.progress_s > 0
    # finish
    ev = None
    for _ in range(20):
        ev = clicker.tick(t, 0.05, 50, 50, eyes_closed=False) or ev
        t += 0.05
    assert ev is not None
    # cooldown blocks
    assert clicker.tick(t, 0.05, 50, 50) is None


def test_dwell_leave_hysteresis():
    cfg = InteractConfig(dwell_s=0.8, leave_confirm_s=0.15, leave_expand=0.2)
    tgt = DwellTarget("a", 100, 100, 200, 200)
    clicker = DwellClicker([tgt], cfg)
    t = 0.0
    clicker.tick(t, 0.05, 150, 150)
    t += 0.05
    assert clicker.active_id == "a"
    # brief leave < confirm — stay active
    clicker.tick(t, 0.05, 500, 500)
    t += 0.05
    clicker.tick(t, 0.05, 150, 150)
    assert clicker.active_id == "a"
    # sustained leave
    for _ in range(5):
        clicker.tick(t, 0.05, 500, 500)
        t += 0.05
    assert clicker.active_id is None


def test_intentional_and_double_blink():
    det = BlinkCommandDetector(InteractConfig(double_blink_max_gap_s=0.5))
    intentional = BlinkEvent(
        t_start=1.0,
        t_end=1.8,
        duration_s=0.8,
        min_openness=0.05,
        closing_s=0.3,
        opening_s=0.3,
        kind="intentional",
    )
    cmd = det.on_blink_event(intentional)
    assert cmd is not None and cmd.kind == "intentional"

    b1 = BlinkEvent(1.0, 1.15, 0.15, 0.1, 0.05, 0.05, "blink")
    b2 = BlinkEvent(1.3, 1.45, 0.15, 0.1, 0.05, 0.05, "blink")
    assert det.on_blink_event(b1) is None
    cmd2 = det.on_blink_event(b2)
    assert cmd2 is not None and cmd2.kind == "double"


def test_auto_scroll_and_away_pause():
    sc = AutoScroller(InteractConfig(scroll_down_s=0.5, scroll_up_s=0.5))
    assert sc.update(0.0, 0.95) is None
    ev = sc.update(0.6, 0.95)
    assert ev is not None and ev.direction == "down"

    away = AwayPause(InteractConfig(away_pause_s=0.5, return_resume_s=0.3))
    assert away.update(0.0, face_present=False, onscreen=False) is False
    assert away.update(0.6, face_present=False, onscreen=False) is True
    assert away.update(0.7, face_present=True, onscreen=True) is True
    assert away.update(1.1, face_present=True, onscreen=True) is False
