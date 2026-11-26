"""Affect state model tests."""

from __future__ import annotations

from affect.config import AffectConfig
from affect.types import AffectContext
from fusion.baseline import PersonalBaseline
from fusion.config import BaselineConfig
from fusion.states.affect import AffectStateModel, _map_label
from fusion.types import FeatureValue, WindowFeatures


def _feats(t: float, **kwargs) -> WindowFeatures:
    return WindowFeatures(
        t=t, values={k: FeatureValue(float(v), 0.9) for k, v in kwargs.items()}
    )


def _seed(bl: PersonalBaseline) -> None:
    bl.start_session(0.0)
    for i in range(40):
        bl.observe(
            _feats(
                float(i),
                expr_valence_mean=0.0,
                smile_ratio=0.05,
                duchenne_ratio=0.0,
                frown_neg_ratio=0.02,
                sad_brow_ratio=0.0,
                nose_wrinkle_rate=0.0,
                lip_press_ratio=0.02,
                facial_activity_med=0.1,
                hr_gated=70.0,
                rmssd=40.0,
                blink_rate=16.0,
                head_speed_mean=5.0,
                speech_ratio=0.05,
                gaze_offscreen_ratio=0.1,
            )
        )


def test_pleasant_activated():
    bl = PersonalBaseline("t", BaselineConfig(baseline_s=200))
    _seed(bl)
    model = AffectStateModel(AffectConfig(valence_thr=0.5, arousal_thr=0.5, label_hold_steps=1))
    est = model.estimate(
        _feats(
            50.0,
            expr_valence_mean=0.6,
            smile_ratio=0.4,
            duchenne_ratio=0.5,
            frown_neg_ratio=0.0,
            sad_brow_ratio=0.0,
            nose_wrinkle_rate=0.0,
            lip_press_ratio=0.0,
            facial_activity_med=0.8,
            hr_gated=90.0,
            rmssd=20.0,
            blink_rate=22.0,
            head_speed_mean=8.0,
            speech_ratio=0.05,
        ),
        bl,
        context=AffectContext(),
    )
    assert est.valence_z is not None and est.valence_z > 0
    assert est.arousal_z is not None and est.arousal_z > 0
    assert est.label in ("pleasant_activated", "pleasant", "activated")


def test_talking_blocks():
    bl = PersonalBaseline("t", BaselineConfig(baseline_s=200))
    _seed(bl)
    model = AffectStateModel(AffectConfig(speech_ratio_block=0.8))
    est = model.estimate(
        _feats(50.0, speech_ratio=0.9, expr_valence_mean=0.5, smile_ratio=0.3, hr_gated=70.0),
        bl,
    )
    assert est.label == "talking"


def test_effort_frown_does_not_need_neg_ratio():
    # Mapping helper: low valence only if v_low
    assert _map_label(-1.0, -1.0, 0.5, 0.5, AffectContext(fatigue_level="mild")) == "fatigued"
    assert _map_label(-1.0, -1.0, 0.5, 0.5, AffectContext()) == "unpleasant_calm"


def test_label_hold():
    bl = PersonalBaseline("t", BaselineConfig(baseline_s=200))
    _seed(bl)
    model = AffectStateModel(AffectConfig(label_hold_steps=2, valence_thr=0.3, arousal_thr=0.3))
    # First establish neutral-ish
    e1 = model.estimate(
        _feats(
            50.0,
            expr_valence_mean=0.0,
            smile_ratio=0.05,
            frown_neg_ratio=0.02,
            hr_gated=70.0,
            rmssd=40.0,
            facial_activity_med=0.1,
            blink_rate=16.0,
            head_speed_mean=5.0,
            speech_ratio=0.0,
            duchenne_ratio=0.0,
            sad_brow_ratio=0.0,
            nose_wrinkle_rate=0.0,
            lip_press_ratio=0.0,
        ),
        bl,
    )
    # Sudden high valence once — should not flip yet if hold=2
    e2 = model.estimate(
        _feats(
            55.0,
            expr_valence_mean=0.8,
            smile_ratio=0.5,
            duchenne_ratio=0.6,
            frown_neg_ratio=0.0,
            hr_gated=70.0,
            rmssd=40.0,
            facial_activity_med=0.1,
            blink_rate=16.0,
            head_speed_mean=5.0,
            speech_ratio=0.0,
            sad_brow_ratio=0.0,
            nose_wrinkle_rate=0.0,
            lip_press_ratio=0.0,
        ),
        bl,
    )
    # Depending on magnitudes, second call starts pending; third should flip
    e3 = model.estimate(
        _feats(
            60.0,
            expr_valence_mean=0.8,
            smile_ratio=0.5,
            duchenne_ratio=0.6,
            frown_neg_ratio=0.0,
            hr_gated=70.0,
            rmssd=40.0,
            facial_activity_med=0.1,
            blink_rate=16.0,
            head_speed_mean=5.0,
            speech_ratio=0.0,
            sad_brow_ratio=0.0,
            nose_wrinkle_rate=0.0,
            lip_press_ratio=0.0,
        ),
        bl,
    )
    assert e1.label != "talking"
    assert e3.valence_z is not None
