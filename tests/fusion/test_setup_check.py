"""A15 setup gate decisions from synthetic frame observations."""

from fusion.config import SetupConfig
from fusion.setup_check import SetupCheck, SetupObservation, judge


def _ok(t: float) -> SetupObservation:
    return SetupObservation(t=t, ipd_px=80, omega_deg_s=1.0, face_speed=0.05)


def test_ready_after_full_window():
    frames = [_ok(i * 0.5) for i in range(20)]
    status = judge(frames, elapsed_s=8.0, config=SetupConfig())
    assert status.ready
    assert status.message == "可以开始"


def test_warming_before_window():
    status = judge([_ok(0), _ok(1)], elapsed_s=7.0)
    assert not status.ready
    assert status.primary == "warming"


def test_no_face_outranks_motion():
    frames = []
    for i in range(10):
        frames.append(
            SetupObservation(
                t=float(i),
                no_face=i < 5,
                ipd_px=None if i < 5 else 80,
                omega_deg_s=80,
                face_speed=5,
            )
        )
    status = judge(frames, elapsed_s=8)
    assert status.primary == "no_face"


def test_early_bad_frames_still_fail_at_eight_seconds():
    frames = [SetupObservation(t=float(i), no_face=True) for i in range(7)]
    frames.append(_ok(7))
    status = judge(frames, elapsed_s=8)
    assert not status.ready
    assert status.primary == "no_face"


def test_blur_below_fraction_does_not_fail():
    frames = [_ok(i) for i in range(10)]
    frames[0].blur = True
    status = judge(frames, elapsed_s=8)
    assert status.ready


def test_dark_fails_and_outranks_motion():
    frames = []
    for i in range(10):
        frames.append(
            SetupObservation(
                t=float(i),
                ipd_px=80,
                dark=True,
                omega_deg_s=80,
                face_speed=5,
            )
        )
    status = judge(frames, elapsed_s=8)
    assert not status.ready
    assert status.primary == "dark"
    assert "正面光线" in status.message


def test_bright_fails():
    frames = [
        SetupObservation(t=float(i), ipd_px=80, bright=True, omega_deg_s=1.0, face_speed=0.05)
        for i in range(10)
    ]
    status = judge(frames, elapsed_s=8)
    assert not status.ready
    assert status.primary == "bright"


def test_glare_below_fraction_does_not_fail():
    frames = [_ok(i) for i in range(10)]
    frames[0].glare = True
    frames[1].glare = True
    status = judge(frames, elapsed_s=8)
    assert status.ready


def test_glare_above_fraction_fails_after_bright():
    frames = [
        SetupObservation(t=float(i), ipd_px=80, glare=True, omega_deg_s=1.0, face_speed=0.05)
        for i in range(10)
    ]
    status = judge(frames, elapsed_s=8)
    assert not status.ready
    assert status.primary == "glare"


def test_dark_below_fraction_does_not_fail():
    frames = [_ok(i) for i in range(10)]
    frames[0].dark = True
    frames[1].dark = True
    status = judge(frames, elapsed_s=8)
    assert status.ready


def test_sliding_window_can_pass_after_a_bad_start():
    cfg = SetupConfig(window_s=8)
    check = SetupCheck(cfg)
    status = None
    for i in range(8):
        status = check.update(SetupObservation(t=float(i), no_face=True))
    assert status is not None and not status.ready
    for i in range(8, 17):
        status = check.update(_ok(float(i)))
    assert status.ready


def test_sliding_window_recovers_after_dark():
    cfg = SetupConfig(window_s=8)
    check = SetupCheck(cfg)
    status = None
    for i in range(9):
        status = check.update(
            SetupObservation(t=float(i), ipd_px=80, dark=True, omega_deg_s=1.0, face_speed=0.05)
        )
    assert status is not None and status.primary == "dark"
    for i in range(9, 18):
        status = check.update(_ok(float(i)))
    assert status.ready
