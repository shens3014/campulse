"""A3 eye-health unit tests (no camera)."""

from __future__ import annotations

from apps.eye_health.blink_health import BlinkHealthMonitor
from apps.eye_health.scheduler import HealthScheduler
from apps.eye_health.screen_time import ScreenTimeTracker
from eye.types import (
    BlinkState,
    EventState,
    FrameEyeState,
    GazeState,
    HeadPose,
    PupilState,
    QualityState,
)
from fusion.config import HealthConfig


def _state(t: float, direction: str = "center", valid: bool = True) -> FrameEyeState:
    return FrameEyeState(
        t=t,
        frame_idx=0,
        quality=QualityState(1.0, valid),
        pose=HeadPose(0.0, 0.0, 0.0, "mediapipe", True),
        blink=BlinkState(),
        gaze=GazeState(direction=direction),  # type: ignore[arg-type]
        pupil=PupilState(),
        event=EventState(),
    )


def test_202020_triggers_after_streak():
    cfg = HealthConfig(screen_streak_s=10.0, rest_confirm_s=3.0, leave_clear_s=1.0)
    tr = ScreenTimeTracker(cfg)
    prompt = None
    for i in range(1, 15):
        prompt = tr.update(_state(float(i), "center")) or prompt
    assert prompt is not None
    assert prompt.kind == "202020"
    # Look away long enough to clear
    for i in range(15, 25):
        tr.update(_state(float(i), "left"))
    assert tr.on_screen_accum_s == 0.0
    assert tr.rest_completed >= 1


def test_low_blink_alert():
    cfg = HealthConfig(blink_window_s=60.0, low_blink_rate_min=6.0)
    mon = BlinkHealthMonitor(cfg)
    # only 1 blink in 60s window at t=60
    mon.observe_blink(10.0, "blink")
    alert = mon.update(60.0)
    assert alert is not None
    assert alert.kind == "low_blink"


def test_scheduler_duty_cycle():
    cfg = HealthConfig(
        low_fps=5.0,
        sample_fps=30.0,
        sample_every_s=10.0,
        sample_dur_s=2.0,
        sleep_after_no_face_s=5.0,
        sleep_fps=1.0,
    )
    sch = HealthScheduler(cfg)
    s0 = sch.update(0.0, True)
    assert s0.mode in ("low", "sample")
    # no face for long → sleep
    for t in range(1, 10):
        st = sch.update(float(t), False)
    assert st.mode == "sleep"


def test_scheduler_retains_face_observation_between_detections():
    sched = HealthScheduler(HealthConfig(sleep_after_no_face_s=5.0))
    assert sched.update(0.0).mode == "low"
    sched.update(1.0, face_present=False)
    assert sched.update(5.0).mode == "low"
    assert sched.update(6.0).mode == "sleep"
    assert sched.update(6.5).mode == "sleep"
    assert sched.update(7.0, face_present=True).mode == "low"
    assert sched.update(8.0).mode == "low"
