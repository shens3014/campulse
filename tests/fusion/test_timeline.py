"""Timeline unit tests with synthetic series (no camera)."""

from __future__ import annotations

import numpy as np

from eye.types import (
    BlinkState,
    EventState,
    EyeExtras,
    FrameEyeState,
    GazeState,
    HeadPose,
    PupilState,
    QualityState,
)
from fusion.io import bvp_csv_writer, load_bvp_csv
from fusion.timeline import Timeline
from fusion.types import BvpChunk, TimelineEvent


def _eye(t: float, idx: int = 0) -> FrameEyeState:
    return FrameEyeState(
        t=t,
        frame_idx=idx,
        quality=QualityState(1.0, True),
        pose=HeadPose(0.0, 0.0, 0.0, "mediapipe", True),
        blink=BlinkState(),
        gaze=GazeState(),
        pupil=PupilState(),
        event=EventState(),
        extras=EyeExtras(canthal_px=100.0),
    )


def test_eye_and_bvp_slice_different_rates():
    tl = Timeline()
    tl.set_t0(100.0)
    # Eye ~25 Hz for 1 s
    for i in range(25):
        tl.add_eye(_eye(i / 25.0, i))
    # BVP 30 Hz
    t = np.arange(0, 1.0, 1 / 30)
    chunk = BvpChunk(t=t, bvp_raw=np.sin(2 * np.pi * 1.2 * t), bvp_filtered=np.sin(2 * np.pi * 1.2 * t))
    tl.add_bvp(chunk)

    eye = tl.eye_slice(0.2, 0.6)
    bvp = tl.bvp_slice(0.2, 0.6)
    assert len(eye) >= 8
    assert len(bvp) >= 10
    assert all(0.2 <= f.t < 0.6 for f in eye.frames)
    assert np.all((bvp.t >= 0.2) & (bvp.t < 0.6))


def test_trim_keeps_recent_eye_and_bvp():
    tl = Timeline()
    tl.config.keep_s = 2.0
    for i in range(50):
        tl.add_eye(_eye(float(i), i))
    t = np.arange(0.0, 50.0, 1.0)
    tl.add_bvp(BvpChunk(t=t, bvp_raw=t, bvp_filtered=t))
    assert tl.n_eye <= 5
    assert tl.n_bvp <= 5
    # keep_s=2 with last t=49 → cutoff=47; oldest kept frame is t=47
    assert tl._eye[0][0].t >= 47.0 - 1e-6


def test_session_bvp_archive_outlasts_realtime_window(tmp_path):
    timeline = Timeline()
    path = tmp_path / "bvp.csv"
    times = np.arange(360 * 30) / 30.0
    with bvp_csv_writer(path) as append:
        assert not path.exists()
        for chunk_times in times.reshape((-1, 30)):
            chunk = BvpChunk(t=chunk_times, bvp_raw=chunk_times, bvp_filtered=-chunk_times)
            timeline.add_bvp(chunk)
            append(chunk)
    assert timeline.bvp_slice(0, 360).t[0] > 59
    recorded = load_bvp_csv(path)
    np.testing.assert_allclose(recorded.t, times, atol=5e-7)
    np.testing.assert_allclose(recorded.bvp_raw, times)
    np.testing.assert_allclose(recorded.bvp_filtered, -times)


def test_events_kept_whole_session():
    tl = Timeline()
    tl.config.keep_s = 1.0
    tl.add_event(TimelineEvent(t=0.1, kind="exposure", payload={"v": 1}))
    for i in range(20):
        tl.add_eye(_eye(float(i)))
    assert len(tl.events) == 1
