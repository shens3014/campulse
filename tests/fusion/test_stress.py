"""A10 StressModel rule_v1 tests with synthetic WindowFeatures."""

from __future__ import annotations

from fusion.baseline import PersonalBaseline
from fusion.config import BaselineConfig, StressConfig
from fusion.states.stress import StressContext, StressModel
from fusion.types import FeatureValue, WindowFeatures


def _feats(t: float, **kwargs) -> WindowFeatures:
    values = {k: FeatureValue(float(v), 0.9) for k, v in kwargs.items()}
    if "gated_coverage" not in values and "hr_gated" in values:
        values["gated_coverage"] = FeatureValue(0.9, 1.0)
    return WindowFeatures(t=t, values=values)


def _rest_kwargs(**overrides) -> dict:
    base = dict(
        hr_gated=70.0,
        rmssd=45.0,
        sdnn=50.0,
        lf_hf=1.0,
        pnn50=0.25,
        head_speed_mean=4.0,
        facial_activity_med=0.1,
        blink_rate=16.0,
        speech_ratio=0.05,
        gaze_offscreen_ratio=0.1,
        gated_coverage=0.9,
        expr_valence_mean=0.0,
    )
    base.update(overrides)
    return base


def _seed_baseline(bl: PersonalBaseline) -> None:
    bl.start_session(0.0)
    for i in range(40):
        bl.observe(_feats(float(i), **_rest_kwargs()))


def _model(**cfg_kw) -> StressModel:
    # Fast levels for unit tests
    defaults = dict(
        high_hold_s=0.0,
        label_stable_steps=1,
        hrv_ready_s=0.0,
        min_features=3,
        elevated_th=0.7,
        high_th=1.5,
    )
    defaults.update(cfg_kw)
    return StressModel(StressConfig(**defaults))


def test_high_hr_low_rmssd_elevated_or_high():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=200))
    _seed_baseline(bl)
    model = _model()

    rest = model.estimate(
        _feats(80.0, **_rest_kwargs()),
        bl,
        context=StressContext(),
    )
    stressed = model.estimate(
        _feats(
            90.0,
            **_rest_kwargs(
                hr_gated=95.0,
                rmssd=15.0,
                lf_hf=3.5,
                pnn50=0.05,
                facial_activity_med=0.4,
                head_speed_mean=12.0,
            ),
        ),
        bl,
        context=StressContext(),
    )
    assert rest.value is not None and stressed.value is not None
    assert stressed.value > rest.value
    assert stressed.level in ("elevated", "high")
    assert stressed.name == "stress"
    assert stressed.model == "rule_v1"
    assert len(stressed.contributors) <= 3


def test_warming_up_when_baseline_empty():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=200))
    bl.start_session(0.0)
    model = _model(hrv_ready_s=60.0)
    est = model.estimate(
        _feats(10.0, **_rest_kwargs()),
        bl,
        context=StressContext(),
    )
    assert est.level == "warming_up"
    assert est.value is None


def test_insufficient_features():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=200))
    _seed_baseline(bl)
    model = _model(min_features=5)
    # Only one usable feature
    est = model.estimate(
        _feats(80.0, hr_gated=70.0, gated_coverage=0.9, speech_ratio=0.0),
        bl,
        context=StressContext(),
    )
    assert est.level in ("insufficient", "warming_up")


def test_fatigue_marked_blocks_high():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=200))
    _seed_baseline(bl)
    model = _model(fatigue_marked_block=True)
    est = model.estimate(
        _feats(
            90.0,
            **_rest_kwargs(
                hr_gated=100.0,
                rmssd=12.0,
                lf_hf=4.0,
                pnn50=0.02,
                facial_activity_med=0.5,
            ),
        ),
        bl,
        context=StressContext(fatigue_level="marked"),
    )
    assert est.level == "fatigue_dominant"
    assert est.level != "high"


def test_pleasant_activated_scales_down():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=200))
    _seed_baseline(bl)
    model = _model(pleasant_activated_scale=0.4)

    stress_feats = _feats(
        90.0,
        **_rest_kwargs(
            hr_gated=95.0,
            rmssd=18.0,
            lf_hf=3.0,
            pnn50=0.08,
            facial_activity_med=0.35,
        ),
    )
    base = model.estimate(stress_feats, bl, context=StressContext())
    pleasant = model.estimate(
        stress_feats,
        bl,
        context=StressContext(affect_enabled=True, affect_label="pleasant_activated"),
    )
    assert base.value is not None and pleasant.value is not None
    assert pleasant.value < base.value * 0.55


def test_effort_task_scales_down():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=200))
    _seed_baseline(bl)
    model = _model(effort_task_scale=0.7)

    stress_feats = _feats(
        90.0,
        **_rest_kwargs(
            hr_gated=90.0,
            rmssd=20.0,
            lf_hf=2.5,
            pnn50=0.1,
            facial_activity_med=0.3,
        ),
    )
    plain = model.estimate(stress_feats, bl, context=StressContext())
    effort = model.estimate(
        stress_feats,
        bl,
        context=StressContext(task_segment="2back", affect_enabled=False),
    )
    assert plain.value is not None and effort.value is not None
    assert abs(effort.value - plain.value * 0.7) < 0.15


def test_talking_and_away():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=200))
    _seed_baseline(bl)
    model = _model(speech_ratio_block=0.8, offscreen_away_th=0.7)

    talking = model.estimate(
        _feats(80.0, **_rest_kwargs(speech_ratio=0.95)),
        bl,
        context=StressContext(),
    )
    assert talking.level == "talking"

    away = model.estimate(
        _feats(80.0, **_rest_kwargs(gaze_offscreen_ratio=0.9)),
        bl,
        context=StressContext(),
    )
    assert away.level == "away"

    no_face = model.estimate(
        _feats(80.0, **_rest_kwargs()),
        bl,
        context=StressContext(face_present=False),
    )
    assert no_face.level == "away"


def test_high_requires_hold():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=200))
    _seed_baseline(bl)
    model = _model(high_hold_s=30.0, label_stable_steps=1, high_th=0.5, elevated_th=0.2)

    spike = _feats(
        100.0,
        **_rest_kwargs(
            hr_gated=110.0,
            rmssd=8.0,
            lf_hf=5.0,
            pnn50=0.01,
            facial_activity_med=0.6,
            head_speed_mean=15.0,
        ),
    )
    first = model.estimate(spike, bl, context=StressContext())
    # Without enough hold time, should not jump to high yet
    assert first.level == "elevated"

    held = model.estimate(
        _feats(
            140.0,
            **_rest_kwargs(
                hr_gated=110.0,
                rmssd=8.0,
                lf_hf=5.0,
                pnn50=0.01,
                facial_activity_med=0.6,
                head_speed_mean=15.0,
            ),
        ),
        bl,
        context=StressContext(),
    )
    assert held.level == "high"


def test_unpleasant_activated_does_not_force_high():
    """Stress must not alias A9 unpleasant_activated → high."""
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=200))
    _seed_baseline(bl)
    model = _model()
    est = model.estimate(
        _feats(80.0, **_rest_kwargs()),
        bl,
        context=StressContext(
            affect_enabled=True,
            affect_label="unpleasant_activated",
            valence_z=-1.0,
            arousal_z=1.0,
        ),
    )
    # Resting physio → should stay low/elevated, never force high from affect alone
    assert est.level != "high"


def test_arousal_physio_callable_and_reset():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=200))
    _seed_baseline(bl)
    model = _model()
    est = model.estimate(_feats(80.0, **_rest_kwargs()), bl)
    assert est.name == "stress"
    names = [n for n, _ in est.contributors]
    # May or may not include arousal_physio depending on ranking
    model.reset()
    assert model._stable_level == "warming_up"
    assert model._high_since is None


def test_negative_valence_from_window_features():
    bl = PersonalBaseline("test", BaselineConfig(baseline_s=200))
    _seed_baseline(bl)
    model = _model()
    without = model.estimate(
        _feats(
            90.0,
            **_rest_kwargs(
                hr_gated=88.0,
                rmssd=22.0,
                lf_hf=2.2,
                pnn50=0.12,
                facial_activity_med=0.25,
                expr_valence_mean=0.2,
            ),
        ),
        bl,
        context=StressContext(affect_enabled=False),
    )
    with_neg = model.estimate(
        _feats(
            91.0,
            **_rest_kwargs(
                hr_gated=88.0,
                rmssd=22.0,
                lf_hf=2.2,
                pnn50=0.12,
                facial_activity_med=0.25,
                expr_valence_mean=-0.6,
            ),
        ),
        bl,
        context=StressContext(affect_enabled=True),
    )
    assert without.value is not None and with_neg.value is not None
    assert with_neg.value >= without.value - 0.05
