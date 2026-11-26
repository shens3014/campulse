"""BlinkEvent list tests."""

from __future__ import annotations

from eye.blink import BlinkDetector
from eye.config import EyeConfig


def test_blink_event_emitted():
    cfg = EyeConfig(warmup_s=0, ear_open_window_s=5, closing_confirm_frames=2)
    det = BlinkDetector(cfg)
    fps = 30
    for i in range(60):
        det.update(t=i / fps, ear=0.30, pitch=0.0, iris_rel_y=0.0, valid=True)
    t0 = 60 / fps
    for i in range(5):
        det.update(t=t0 + i / fps, ear=0.08, pitch=0.0, iris_rel_y=0.0, valid=True)
    last = None
    for i in range(5, 12):
        st = det.update(t=t0 + i / fps, ear=0.30, pitch=0.0, iris_rel_y=0.0, valid=True)
        if st.last_event is not None:
            last = st.last_event
    assert last is not None
    assert last.kind in ("blink", "partial")
    assert last.duration_s > 0
    assert last.closing_s >= 0 and last.opening_s >= 0
    assert len(det.blink_events) >= 1


def test_intentional_long_blink_kind():
    cfg = EyeConfig(
        max_blink_s=0.5,
        intentional_blink_min_s=0.6,
        intentional_blink_max_s=1.5,
        closing_confirm_frames=2,
    )
    det = BlinkDetector(cfg)
    fps = 30
    for i in range(40):
        det.update(t=i / fps, ear=0.30, valid=True)
    t0 = 40 / fps
    # Hold closed ~0.9 s then open
    n_closed = int(0.9 * fps)
    for i in range(n_closed):
        det.update(t=t0 + i / fps, ear=0.05, valid=True)
    st = None
    for i in range(n_closed, n_closed + 10):
        st = det.update(t=t0 + i / fps, ear=0.30, valid=True)
        if st.last_event is not None:
            break
    assert st is not None and st.last_event is not None
    assert st.last_event.kind == "intentional"
    assert det.long_closure_count >= 1
