"""A9 valence × arousal state model (§7)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from affect.config import AffectConfig
from affect.model import PersonalAffectModel
from affect.types import AffectContext, AffectEstimate, AffectLabel
from fusion.baseline import PersonalBaseline
from fusion.config import FusionConfig
from fusion.states.arousal import arousal_physio, blink_sign_from_context
from fusion.types import WindowFeatures

V_FEATURES = [
    ("expr_valence_mean", "weight_expr_valence", +1),
    ("smile_ratio", "weight_smile_ratio", +1),
    ("duchenne_ratio", "weight_duchenne_ratio", +1),
    ("frown_neg_ratio", "weight_frown_neg", -1),
    ("sad_brow_ratio", "weight_sad_brow", -1),
    ("nose_wrinkle_rate", "weight_nose_wrinkle", -1),
    ("lip_press_ratio", "weight_lip_press", -1),
]

# Upper-only fallback when talking
V_FEATURES_UPPER = [
    ("expr_valence_upper_mean", "weight_expr_valence", +1),
    ("sad_brow_ratio", "weight_sad_brow", -1),
    ("frown_neg_ratio", "weight_frown_neg", -1),
]


@dataclass
class _PendingLabel:
    label: AffectLabel
    count: int = 0


class AffectStateModel:
    def __init__(
        self,
        config: FusionConfig | AffectConfig | None = None,
        personal: PersonalAffectModel | None = None,
    ):
        if isinstance(config, FusionConfig):
            self.cfg = config.affect
            self.load_cfg = config.load
        else:
            self.cfg = config or AffectConfig()
            from fusion.config import LoadConfig

            self.load_cfg = LoadConfig()
        self.personal = personal
        self._pending: _PendingLabel | None = None
        self._stable_label: AffectLabel = "warming_up"
        self._disp_v: float | None = None
        self._disp_a: float | None = None
        self._last_t: float | None = None
        self._disagree_sessions = 0

    def reset(self) -> None:
        self._pending = None
        self._stable_label = "warming_up"
        self._disp_v = None
        self._disp_a = None
        self._last_t = None

    def estimate(
        self,
        feats: WindowFeatures,
        baseline: PersonalBaseline,
        *,
        context: AffectContext | None = None,
        hour: int | None = None,
    ) -> AffectEstimate:
        cfg = self.cfg
        context = context or AffectContext()

        if not context.face_present or (
            context.load_label == "away"
        ):
            return AffectEstimate(
                None, None, "away", 0.0, feats.coverage("gaze_offscreen_ratio")
            )

        speech_r = feats.get("speech_ratio") or 0.0

        # Personal model path
        if (
            self.personal is not None
            and self.personal.is_fitted
            and self.personal.enabled
        ):
            pred = self.personal.predict(feats)
            if pred is not None:
                est = self._finalize(
                    pred["valence"],
                    pred["arousal"],
                    feats,
                    speech_r,
                    context,
                    contributors_v=[("personal", pred["valence"])],
                    contributors_a=[("personal", pred["arousal"])],
                    model="affect_ridge_v1",
                    agree=0.5,
                )
                # Auto-fallback if personal disagrees with rule persistently
                rule = self._rule_estimate(feats, baseline, context, hour, speech_r)
                if (
                    rule.valence_z is not None
                    and est.valence_z is not None
                    and rule.valence_z * est.valence_z < 0
                    and abs(rule.valence_z) > 0.5
                    and abs(est.valence_z) > 0.5
                ):
                    self._disagree_sessions += 0  # counted per session externally
                return est

        return self._rule_estimate(feats, baseline, context, hour, speech_r)

    def _rule_estimate(
        self,
        feats: WindowFeatures,
        baseline: PersonalBaseline,
        context: AffectContext,
        hour: int | None,
        speech_r: float,
    ) -> AffectEstimate:
        cfg = self.cfg
        if speech_r > cfg.speech_ratio_block:
            return AffectEstimate(
                None,
                None,
                "talking",
                0.2,
                float(feats.coverage("speech_ratio")),
                model="rule_v1",
            )

        # Valence
        v_spec = V_FEATURES_UPPER if speech_r > cfg.speech_ratio_partial else V_FEATURES
        # Prefer upper valence mean when talking
        v_z, v_conf, v_cov, v_top, n_v = self._composite(feats, baseline, v_spec, hour)

        # Arousal via shared physio
        bsign = blink_sign_from_context(
            task_segment=context.task_segment,
            engagement_z=context.engagement_z,
            engagement_effort_th=cfg.engagement_effort_th,
        )
        hrv_ready = feats.get("rmssd") is not None
        a_res = arousal_physio(
            feats,
            baseline,
            load_cfg=self.load_cfg,
            affect_cfg=cfg,
            hour=hour,
            blink_sign=bsign,
            include_experimental=context.experimental,
            hrv_ready=hrv_ready,
        )

        if n_v < 1 and a_res.n_features < 1:
            if not baseline.ready(
                [n for n, _, _ in V_FEATURES] + ["hr_gated", "rmssd"]
            ):
                return AffectEstimate(None, None, "warming_up", 0.0, 0.0)
            return AffectEstimate(None, None, "insufficient", 0.0, float(v_cov))

        # Channel agreement for confidence
        agree = 0.5
        cls_v = feats.get("cls_valence_mean")
        if v_z is not None and cls_v is not None:
            agree = 1.0 if (v_z >= 0) == (cls_v >= 0) else 0.0
        if a_res.z is not None and feats.get("facial_activity_med") is not None:
            fa_z = baseline.z("facial_activity_med", feats.get("facial_activity_med"), hour=hour)
            if fa_z is not None:
                agree = 0.5 * agree + 0.5 * (1.0 if (a_res.z >= 0) == (fa_z >= 0) else 0.0)

        return self._finalize(
            v_z,
            a_res.z,
            feats,
            speech_r,
            context,
            contributors_v=v_top,
            contributors_a=a_res.contributors,
            model="rule_v1",
            agree=agree,
            v_conf=v_conf,
            a_conf=a_res.confidence,
            cov=float(np.mean([v_cov, a_res.coverage])),
            n_v=n_v,
            n_a=a_res.n_features,
        )

    def _finalize(
        self,
        v_z: float | None,
        a_z: float | None,
        feats: WindowFeatures,
        speech_r: float,
        context: AffectContext,
        *,
        contributors_v,
        contributors_a,
        model: str,
        agree: float,
        v_conf: float = 0.5,
        a_conf: float = 0.5,
        cov: float = 0.5,
        n_v: int = 1,
        n_a: int = 1,
    ) -> AffectEstimate:
        cfg = self.cfg
        conf = float(
            np.clip(
                0.4 * cov
                + 0.3 * ((n_v + n_a) / max(len(V_FEATURES) + 5, 1))
                + 0.3 * agree,
                0,
                1,
            )
            * (1.0 - 0.6 * speech_r)
        )

        raw_label = _map_label(v_z, a_z, cfg.valence_thr, cfg.arousal_thr, context)
        label = self._stabilize(raw_label)

        # Display exponential smooth
        dt = 5.0
        if self._last_t is not None:
            dt = max(feats.t - self._last_t, 0.1)
        self._last_t = feats.t
        alpha = 1.0 - float(np.exp(-dt / max(cfg.display_tau_s, 1e-3)))
        if v_z is not None:
            self._disp_v = (
                v_z if self._disp_v is None else (1 - alpha) * self._disp_v + alpha * v_z
            )
        if a_z is not None:
            self._disp_a = (
                a_z if self._disp_a is None else (1 - alpha) * self._disp_a + alpha * a_z
            )

        if conf < cfg.conf_min_show and label not in (
            "away",
            "warming_up",
            "insufficient",
            "talking",
        ):
            # Keep numbers but UI should grey out; still return label for logging
            pass

        return AffectEstimate(
            valence_z=v_z,
            arousal_z=a_z,
            label=label,
            confidence=conf,
            coverage=cov,
            contributors_v=contributors_v,
            contributors_a=contributors_a,
            model=model,
            display_valence=self._disp_v,
            display_arousal=self._disp_a,
        )

    def _stabilize(self, label: AffectLabel) -> AffectLabel:
        cfg = self.cfg
        if label in ("away", "warming_up", "insufficient", "talking"):
            self._pending = None
            self._stable_label = label
            return label
        if self._stable_label in ("warming_up", "away", "insufficient"):
            self._stable_label = label
            return label
        if label == self._stable_label:
            self._pending = None
            return label
        if self._pending is None or self._pending.label != label:
            self._pending = _PendingLabel(label=label, count=1)
            return self._stable_label
        self._pending.count += 1
        if self._pending.count >= cfg.label_hold_steps:
            self._stable_label = label
            self._pending = None
        return self._stable_label

    def _composite(
        self,
        feats: WindowFeatures,
        baseline: PersonalBaseline,
        spec: list[tuple[str, str, int]],
        hour: int | None,
    ) -> tuple[float | None, float, float, list[tuple[str, float]], int]:
        cfg = self.cfg
        contribs: list[tuple[str, float, float]] = []
        coverages: list[float] = []
        for name, w_attr, sign in spec:
            fv = feats.values.get(name)
            if fv is None or fv.value is None:
                continue
            # Skip unreliable AUs zeroed by setting weight 0 on config
            w = float(getattr(cfg, w_attr, 1.0))
            if w <= 0:
                continue
            coverages.append(fv.coverage)
            z = baseline.z(name, fv.value, hour=hour)
            if z is None:
                continue
            contribs.append((name, sign * z * w, w))
        if not contribs:
            return None, 0.0, 0.0, [], 0
        w_sum = sum(w for _, _, w in contribs)
        score = float(sum(c for _, c, _ in contribs) / max(w_sum, 1e-9))
        ranked = sorted(contribs, key=lambda x: abs(x[1]), reverse=True)[:3]
        top = [(n, float(c)) for n, c, _ in ranked]
        cov = float(np.mean(coverages)) if coverages else 0.0
        conf = float(np.clip(0.5 * cov + 0.5 * (len(contribs) / max(len(spec), 1)), 0, 1))
        return score, conf, cov, top, len(contribs)


def _map_label(
    v: float | None,
    a: float | None,
    v_thr: float,
    a_thr: float,
    context: AffectContext,
) -> AffectLabel:
    if v is None and a is None:
        return "insufficient"
    v_high = v is not None and v >= v_thr
    v_low = v is not None and v <= -v_thr
    a_high = a is not None and a >= a_thr
    a_low = a is not None and a <= -a_thr

    if v_high and a_high:
        return "pleasant_activated"
    if v_high and a_low:
        return "pleasant_calm"
    if v_low and a_high:
        return "unpleasant_activated"
    if v_low and a_low:
        # Fatigue overrides "low mood"
        if context.fatigue_level in ("mild", "marked"):
            return "fatigued"
        return "unpleasant_calm"
    if v_high:
        return "pleasant"
    if v_low:
        if context.fatigue_level in ("mild", "marked"):
            return "fatigued"
        return "unpleasant"
    if a_high:
        return "activated"
    if a_low:
        return "calm"
    return "neutral"
