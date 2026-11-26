"""Shared physiological arousal composite used by A4 load and A9 affect (§7.1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fusion.baseline import PersonalBaseline
from fusion.config import AffectConfig, FusionConfig, LoadConfig
from fusion.types import WindowFeatures

# Default physio feature spec: (name, weight_attr_on_LoadConfig_or_AffectConfig, sign)
# LoadConfig uses weight_hr_gated etc.; AffectConfig mirrors the same names for A.
PHYSIO_FEATURES = [
    ("hr_gated", "weight_hr_gated", +1),
    ("rmssd", "weight_rmssd", -1),
    ("facial_activity_med", "weight_facial_activity", +1),
    ("head_speed_mean", "weight_head_speed_arousal", +1),
    ("blink_rate", "weight_blink_rate_arousal", +1),  # sign may flip via context
    ("pupil_resid", "weight_pupil_resid", +1),
]


@dataclass
class ArousalResult:
    z: float | None
    confidence: float
    coverage: float
    contributors: list[tuple[str, float]]
    n_features: int


def arousal_physio(
    feats: WindowFeatures,
    baseline: PersonalBaseline,
    *,
    load_cfg: LoadConfig | None = None,
    affect_cfg: AffectConfig | None = None,
    hour: int | None = None,
    blink_sign: int = +1,
    include_experimental: bool = False,
    hrv_ready: bool = True,
) -> ArousalResult:
    """Compute shared arousal z from window features.

    blink_sign: +1 for free viewing / emotional arousal; -1 during visual tasks
    where blink rate is suppressed by attention (A4 convention).
    """
    load_cfg = load_cfg or LoadConfig()
    affect_cfg = affect_cfg or AffectConfig()

    def _w(attr: str, default: float) -> float:
        if hasattr(affect_cfg, attr):
            return float(getattr(affect_cfg, attr))
        if hasattr(load_cfg, attr):
            return float(getattr(load_cfg, attr))
        return default

    # Map LoadConfig attrs when AffectConfig doesn't define them
    weight_map = {
        "weight_hr_gated": _w("weight_hr_gated", load_cfg.weight_hr_gated),
        "weight_rmssd": _w("weight_rmssd", load_cfg.weight_rmssd),
        "weight_facial_activity": _w("weight_facial_activity", 0.15),
        "weight_head_speed_arousal": _w(
            "weight_head_speed_arousal", getattr(load_cfg, "weight_head_speed", 1.0) * 0.1
        ),
        "weight_blink_rate_arousal": _w(
            "weight_blink_rate_arousal", load_cfg.weight_blink_rate_load
        ),
        "weight_pupil_resid": _w("weight_pupil_resid", load_cfg.weight_pupil_resid),
    }

    contribs: list[tuple[str, float, float]] = []
    coverages: list[float] = []
    for name, w_attr, sign in PHYSIO_FEATURES:
        if name == "pupil_resid" and not include_experimental:
            continue
        if name == "facial_activity_med" and feats.get(name) is None:
            continue
        fv = feats.values.get(name)
        if fv is None or fv.value is None:
            continue
        if name == "rmssd" and not hrv_ready:
            continue
        coverages.append(fv.coverage)
        z = baseline.z(name, fv.value, hour=hour)
        if z is None:
            continue
        w = float(weight_map.get(w_attr, 1.0))
        s = blink_sign if name == "blink_rate" else sign
        # blink weight reduced in visual-task mode
        if name == "blink_rate" and blink_sign < 0:
            w = min(w, 0.05) if w > 0 else w
        contribs.append((name, s * z * w, w))

    if not contribs:
        return ArousalResult(None, 0.0, 0.0, [], 0)

    w_sum = sum(w for _, _, w in contribs)
    score = float(sum(c for _, c, _ in contribs) / max(w_sum, 1e-9))
    ranked = sorted(contribs, key=lambda x: abs(x[1]), reverse=True)[:3]
    top = [(n, float(c)) for n, c, _ in ranked]
    cov = float(np.mean(coverages)) if coverages else 0.0
    conf = float(np.clip(0.5 * cov + 0.5 * (len(contribs) / 5.0), 0, 1))
    if not hrv_ready:
        conf *= 0.6
    return ArousalResult(score, conf, cov, top, len(contribs))


def blink_sign_from_context(
    *,
    task_segment: str | None,
    engagement_z: float | None,
    engagement_effort_th: float = 0.5,
) -> int:
    visual_tasks = {"0back", "2back", "arithmetic", "arith", "reading"}
    if task_segment in visual_tasks:
        return -1
    if engagement_z is not None and engagement_z >= engagement_effort_th:
        return -1
    return +1
