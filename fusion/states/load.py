"""A4 engagement / cognitive load — stage-1 rule indices (§9.1–9.3)."""

from __future__ import annotations

import numpy as np

from fusion.baseline import PersonalBaseline
from fusion.config import FusionConfig, LoadConfig
from fusion.types import LoadEstimate, LoadLabel, WindowFeatures

# Engagement: feature, weight_attr, sign applied to z before contributing to E
# Positive contribution increases engagement.
E_FEATURES = [
    ("gaze_offscreen_ratio", "weight_onscreen", -1),  # more offscreen → lower E
    ("gaze_bcea", "weight_gaze_bcea", -1),
    ("direction_switch_rate", "weight_direction_switch", -1),
    ("head_speed_mean", "weight_head_speed", -1),
]

# Load / arousal
L_FEATURES = [
    ("hr_gated", "weight_hr_gated", +1),
    ("rmssd", "weight_rmssd", -1),
    ("blink_rate", "weight_blink_rate_load", -1),
    ("pupil_resid", "weight_pupil_resid", +1),
    ("fixation_dur_mean", "weight_fixation_dur", +1),
]


def _quadrant(e: float | None, l: float | None, thr: float) -> LoadLabel:
    if e is None and l is None:
        return "insufficient"
    e_high = e is not None and e >= thr
    e_low = e is not None and e <= -thr
    l_high = l is not None and l >= thr
    l_low = l is not None and l <= -thr
    # mid when |z| < thr
    if e_high and l_high:
        return "high_load_engaged"
    if e_high and (l_low or (l is not None and not l_high)):
        return "focused"
    if e_low and l_high:
        return "tense_distracted"
    if e_low and (l_low or (l is not None and not l_high)):
        return "mind_wander"
    if e_high:
        return "focused"
    if e_low:
        return "mind_wander"
    if l_high:
        return "tense_distracted"
    return "focused" if (e or 0) >= 0 else "mind_wander"


class LoadModel:
    def __init__(self, config: FusionConfig | LoadConfig | None = None):
        if isinstance(config, FusionConfig):
            self.cfg = config.load
        else:
            self.cfg = config or LoadConfig()

    def estimate(
        self,
        feats: WindowFeatures,
        baseline: PersonalBaseline,
        *,
        hour: int | None = None,
        face_present: bool = True,
    ) -> LoadEstimate:
        cfg = self.cfg
        off = feats.get("gaze_offscreen_ratio")
        if (not face_present) or (off is not None and off >= cfg.offscreen_away_th):
            return LoadEstimate(
                engagement_z=None,
                load_z=None,
                label="away",
                engagement_conf=0.0,
                load_conf=0.0,
                coverage=feats.coverage("gaze_offscreen_ratio"),
                model="rule_v1",
            )

        if not baseline.ready([n for n, _, _ in E_FEATURES + L_FEATURES]):
            return LoadEstimate(
                None,
                None,
                "warming_up",
                0.0,
                0.0,
                0.0,
                model="rule_v1",
            )

        e_z, e_conf, e_cov, e_top = self._composite(feats, baseline, E_FEATURES, hour)
        l_z, l_conf, l_cov, l_top = self._composite(feats, baseline, L_FEATURES, hour)

        n_e = len(e_top)  # approximate; better count used features
        # Recount used
        n_e = sum(
            1
            for name, _, _ in E_FEATURES
            if feats.get(name) is not None and baseline.z(name, feats.get(name), hour=hour) is not None
        )
        n_l = sum(
            1
            for name, _, _ in L_FEATURES
            if feats.get(name) is not None and baseline.z(name, feats.get(name), hour=hour) is not None
        )

        if n_e < cfg.min_features_e and n_l < cfg.min_features_l:
            return LoadEstimate(
                None,
                None,
                "insufficient",
                0.0,
                0.0,
                float(np.mean([e_cov, l_cov])),
                model="rule_v1",
            )

        # If HRV missing, L confidence already lower via fewer features
        label = _quadrant(
            e_z if n_e >= cfg.min_features_e else None,
            l_z if n_l >= cfg.min_features_l else None,
            cfg.high_th,
        )
        return LoadEstimate(
            engagement_z=e_z if n_e >= cfg.min_features_e else None,
            load_z=l_z if n_l >= cfg.min_features_l else None,
            label=label,
            engagement_conf=e_conf,
            load_conf=l_conf,
            coverage=float(np.mean([e_cov, l_cov])),
            contributors_e=e_top,
            contributors_l=l_top,
            model="rule_v1",
        )

    def _composite(
        self,
        feats: WindowFeatures,
        baseline: PersonalBaseline,
        spec: list[tuple[str, str, int]],
        hour: int | None,
    ) -> tuple[float | None, float, float, list[tuple[str, float]]]:
        cfg = self.cfg
        contribs: list[tuple[str, float, float]] = []
        coverages: list[float] = []
        for name, w_attr, sign in spec:
            fv = feats.values.get(name)
            if fv is None or fv.value is None:
                continue
            coverages.append(fv.coverage)
            z = baseline.z(name, fv.value, hour=hour)
            if z is None:
                continue
            w = float(getattr(cfg, w_attr))
            contribs.append((name, sign * z * w, w))
        if not contribs:
            return None, 0.0, 0.0, []
        w_sum = sum(w for _, _, w in contribs)
        score = float(sum(c for _, c, _ in contribs) / max(w_sum, 1e-9))
        ranked = sorted(contribs, key=lambda x: abs(x[1]), reverse=True)[:3]
        top = [(n, float(c)) for n, c, _ in ranked]
        cov = float(np.mean(coverages)) if coverages else 0.0
        conf = float(np.clip(0.5 * cov + 0.5 * (len(contribs) / max(len(spec), 1)), 0, 1))
        return score, conf, cov, top
