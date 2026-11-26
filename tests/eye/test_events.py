"""I-VT event classifier with synthetic angle steps."""

from __future__ import annotations

from eye.config import EyeConfig
from eye.events import EventClassifier


def test_saccade_between_fixations():
    cfg = EyeConfig(
        fixation_vel_deg_s=30.0,
        saccade_vel_deg_s=100.0,
        min_fixation_s=0.05,
    )
    clf = EventClassifier(cfg)
    fps = 30.0
    labels = []
    # Fixation at (0,0) for 15 frames
    for i in range(15):
        st = clf.update(t=i / fps, angle_deg=(0.0, 0.0), calibrated=True)
        labels.append(st.label)
    # Jump to (20,0) over 2 frames → high velocity
    st = clf.update(t=15 / fps, angle_deg=(10.0, 0.0), calibrated=True)
    labels.append(st.label)
    st = clf.update(t=16 / fps, angle_deg=(20.0, 0.0), calibrated=True)
    labels.append(st.label)
    # Fixation at (20,0)
    for i in range(17, 35):
        st = clf.update(t=i / fps, angle_deg=(20.0, 0.0), calibrated=True)
        labels.append(st.label)

    assert "saccade" in labels
    assert "fixation" in labels
    assert clf.saccade_count >= 1
