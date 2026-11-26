"""A10 stress state — stage-1 transparent rule index (docs/stress_design.md §7).

Research prototype: personal, relative, non-diagnostic self-awareness metric.
Not a clinical anxiety / depression screen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fusion.baseline import PersonalBaseline
from fusion.config import FusionConfig, LoadConfig, StressConfig
from fusion.states.arousal import arousal_physio, blink_sign_from_context
from fusion.types import StateEstimate, WindowFeatures

# Baseline keys used for warming_up readiness (HRV + core physio).
_BASELINE_KEYS = [
    "hr_gated",
    "rmssd",
    "lf_hf",
    "pnn50",
    "head_speed_mean",
    "facial_activity_med",
]

_EFFORT_TASKS = frozenset({"0back", "2back", "reading", "nback", "0-back", "2-back"})

# Fail / gate levels that bypass stability hold
_FAIL_LEVELS = frozenset(
    {"warming_up", "insufficient", "away", "talking", "fatigue_dominant"}
)


@dataclass
class StressContext:
    face_present: bool = True
    task_segment: str | None = None
    fatigue_level: str | None = None
    load_label: str | None = None
    engagement_z: float | None = None
    load_z: float | None = None
    affect_label: str | None = None
    valence_z: float | None = None
    arousal_z: float | None = None
    affect_enabled: bool = False


@dataclass
class _PendingLevel:
    level: str
    count: int = 0


class StressModel:
    """Stage-1 rule_v1 stress index. PersonalStressModel (S4) not implemented here."""

    def __init__(
        self,
        config: FusionConfig | StressConfig | None = None,
        personal: object | None = None,
    ):
        if isinstance(config, FusionConfig):
            self.cfg = config.stress
            self.load_cfg = config.load
            self.affect_cfg = config.affect
        else:
            self.cfg = config or StressConfig()
            self.load_cfg = LoadConfig()
            from affect.config import AffectConfig

            self.affect_cfg = AffectConfig()
        self.personal = personal  # reserved for S4; ignored in rule_v1
        self._high_since: float | None = None
        self._pending: _PendingLevel | None = None
        self._stable_level: str = "warming_up"
        self._last_estimate: StateEstimate | None = None

    def reset(self) -> None:
        self._high_since = None
        self._pending = None
        self._stable_level = "warming_up"
        self._last_estimate = None

    def estimate(
        self,
        feats: WindowFeatures,
        baseline: PersonalBaseline,
        *,
        context: StressContext | None = None,
        hour: int | None = None,
    ) -> StateEstimate:
        cfg = self.cfg
        ctx = context or StressContext()
        session_t = float(feats.t)
        speech_r = float(feats.get("speech_ratio") or 0.0)
        off = feats.get("gaze_offscreen_ratio")
        gated_cov = feats.get("gated_coverage")
        if gated_cov is None:
            gated_cov = feats.coverage("hr_gated")

        # --- Fail-visible short paths ---
        if (not ctx.face_present) or ctx.load_label == "away" or (
            off is not None and off >= cfg.offscreen_away_th
        ):
            return self._fail(feats, "away", coverage=feats.coverage("gaze_offscreen_ratio"))

        if speech_r > cfg.speech_ratio_block:
            return self._fail(feats, "talking", coverage=float(feats.coverage("speech_ratio")))

        if (
            ctx.fatigue_level == "marked"
            and cfg.fatigue_marked_block
        ):
            # Compute S for logging but force fatigue_dominant (no high)
            est = self._rule_body(
                feats, baseline, ctx, hour, session_t, speech_r, gated_cov, force_level="fatigue_dominant"
            )
            return est

        if gated_cov is not None and gated_cov < cfg.min_gated_coverage:
            return self._fail(
                feats, "insufficient", coverage=float(gated_cov), confidence=0.1
            )

        hrv_ready = session_t >= cfg.hrv_ready_s and feats.get("rmssd") is not None
        if not baseline.ready(_BASELINE_KEYS):
            # Early session: allow weak HR-only only after some features exist
            if session_t < cfg.hrv_ready_s and feats.get("hr_gated") is None:
                return self._fail(feats, "warming_up")
            if not baseline.ready(["hr_gated"]):
                return self._fail(feats, "warming_up")

        return self._rule_body(
            feats, baseline, ctx, hour, session_t, speech_r, gated_cov, hrv_ready=hrv_ready
        )

    def _fail(
        self,
        feats: WindowFeatures,
        level: str,
        *,
        coverage: float = 0.0,
        confidence: float = 0.0,
        value: float | None = None,
    ) -> StateEstimate:
        self._high_since = None
        self._pending = None
        self._stable_level = level
        est = StateEstimate(
            name="stress",
            value=value,
            scale="z",
            level=level,
            confidence=confidence,
            coverage=coverage,
            contributors=[],
            model="rule_v1",
        )
        self._last_estimate = est
        return est

    def _rule_body(
        self,
        feats: WindowFeatures,
        baseline: PersonalBaseline,
        ctx: StressContext,
        hour: int | None,
        session_t: float,
        speech_r: float,
        gated_cov: float | None,
        *,
        hrv_ready: bool | None = None,
        force_level: str | None = None,
    ) -> StateEstimate:
        cfg = self.cfg
        if hrv_ready is None:
            hrv_ready = session_t >= cfg.hrv_ready_s and feats.get("rmssd") is not None

        bsign = blink_sign_from_context(
            task_segment=ctx.task_segment,
            engagement_z=ctx.engagement_z,
        )
        ar = arousal_physio(
            feats,
            baseline,
            load_cfg=self.load_cfg,
            affect_cfg=self.affect_cfg,
            hour=hour,
            blink_sign=bsign,
            include_experimental=False,
            hrv_ready=hrv_ready,
        )

        contribs: list[tuple[str, float, float]] = []  # name, signed*w, w
        coverages: list[float] = []
        n_total = 7  # arousal + rmssd + lf_hf + pnn50 + hr + valence + head

        def _add(name: str, z: float | None, sign: int, w: float, cov: float | None = None) -> None:
            if z is None or w <= 0:
                return
            contribs.append((name, float(sign) * float(z) * float(w), float(w)))
            if cov is not None:
                coverages.append(float(cov))

        if ar.z is not None:
            _add("arousal_physio", ar.z, +1, cfg.weight_arousal_physio, ar.coverage)

        # Explicit HRV / HR terms (overlap with physio is intentional for explainability)
        if hrv_ready:
            fv = feats.values.get("rmssd")
            if fv is not None and fv.value is not None:
                z = baseline.z("rmssd", fv.value, hour=hour)
                _add("rmssd", z, -1, cfg.weight_rmssd, fv.coverage)

        fv = feats.values.get("lf_hf")
        if fv is not None and fv.value is not None:
            z = baseline.z("lf_hf", fv.value, hour=hour)
            _add("lf_hf", z, +1, cfg.weight_lf_hf, fv.coverage)

        fv = feats.values.get("pnn50")
        if fv is not None and fv.value is not None:
            z = baseline.z("pnn50", fv.value, hour=hour)
            _add("pnn50", z, -1, cfg.weight_pnn50, fv.coverage)

        fv = feats.values.get("hr_gated")
        if fv is not None and fv.value is not None and fv.coverage >= cfg.min_gated_coverage:
            z = baseline.z("hr_gated", fv.value, hour=hour)
            _add("hr_gated", z, +1, cfg.weight_hr_gated, fv.coverage)

        valence_z = None
        if ctx.affect_enabled:
            valence_z = ctx.valence_z
            if valence_z is None:
                vv = feats.get("expr_valence_mean")
                if vv is not None:
                    valence_z = baseline.z("expr_valence_mean", vv, hour=hour)
            if valence_z is not None:
                cov_v = feats.coverage("expr_valence_mean") if feats.get("expr_valence_mean") is not None else 0.8
                _add("valence", valence_z, -1, cfg.weight_valence, cov_v)

        use_head = speech_r <= cfg.speech_ratio_partial
        if use_head:
            fv = feats.values.get("head_speed_mean")
            if fv is not None and fv.value is not None:
                z = baseline.z("head_speed_mean", fv.value, hour=hour)
                _add("head_speed_mean", z, +1, cfg.weight_head_speed, fv.coverage)

        if len(contribs) < cfg.min_features:
            if session_t < cfg.hrv_ready_s and ar.n_features < 1:
                return self._fail(feats, "warming_up", coverage=ar.coverage)
            return self._fail(
                feats,
                "insufficient",
                coverage=float(np.mean(coverages)) if coverages else ar.coverage,
            )

        w_sum = sum(w for _, _, w in contribs)
        s_raw = float(sum(c for _, c, _ in contribs) / max(w_sum, 1e-9))

        # --- Context modifiers ---
        s = s_raw
        m_ctx = 1.0
        ctx_contribs: list[tuple[str, float]] = []

        if ctx.fatigue_level == "mild":
            s *= cfg.fatigue_mild_scale
            m_ctx *= 0.8
            ctx_contribs.append(("context:fatigue_mild", -abs(s_raw) * (1.0 - cfg.fatigue_mild_scale)))

        if ctx.affect_label == "pleasant_activated":
            s *= cfg.pleasant_activated_scale
            ctx_contribs.append(
                ("context:pleasant_activated", -abs(s_raw) * (1.0 - cfg.pleasant_activated_scale))
            )

        task = (ctx.task_segment or "").lower().replace(" ", "")
        effort = task in _EFFORT_TASKS or task in {"0back", "2back", "reading"}
        if effort and (not ctx.affect_enabled or (valence_z is not None and valence_z >= 0) or valence_z is None):
            # Non-negative valence (or no affect) → effort-like activation ≠ stress
            if not ctx.affect_enabled or valence_z is None or valence_z >= 0:
                s *= cfg.effort_task_scale
                ctx_contribs.append(
                    ("context:effort_task", -abs(s_raw) * (1.0 - cfg.effort_task_scale))
                )

        if ctx.load_label == "tense_distracted":
            s *= cfg.tense_distracted_boost
            # Cap context contribution so it never dominates physio
            boost_c = abs(s_raw) * (cfg.tense_distracted_boost - 1.0)
            max_phys = max((abs(c) for _, c, _ in contribs), default=0.0)
            boost_c = min(boost_c, 0.5 * max_phys) if max_phys > 0 else boost_c
            ctx_contribs.append(("context:tense_distracted", boost_c))

        ranked = sorted(contribs, key=lambda x: abs(x[1]), reverse=True)
        top = [(n, float(c)) for n, c, _ in ranked[:3]]
        # Optionally surface one context contributor if present
        if ctx_contribs and len(top) >= 1:
            ctx_ranked = sorted(ctx_contribs, key=lambda x: abs(x[1]), reverse=True)
            if abs(ctx_ranked[0][1]) > 0 and all(n != ctx_ranked[0][0] for n, _ in top):
                # Replace weakest of top3 only if context is sizable
                if len(top) < 3 or abs(ctx_ranked[0][1]) >= abs(top[-1][1]) * 0.5:
                    top = top[:2] + [ctx_ranked[0]]

        cov = float(np.mean(coverages)) if coverages else float(ar.coverage)
        if gated_cov is not None:
            cov = float(np.mean([cov, float(gated_cov)]))

        # Agreement: physio arousal vs A9 arousal_z; valence negative with high S
        agree = 0.5
        if ar.z is not None and ctx.arousal_z is not None:
            agree = 1.0 if (ar.z >= 0) == (ctx.arousal_z >= 0) else 0.0
        if valence_z is not None and valence_z < 0 and s > 0:
            agree = 0.5 * agree + 0.5 * 1.0
        elif valence_z is not None and valence_z > 0 and s > 0.5:
            agree = 0.5 * agree + 0.5 * 0.0

        conf = float(
            np.clip(
                0.4 * cov
                + 0.3 * (len(contribs) / float(n_total))
                + 0.3 * agree,
                0.0,
                1.0,
            )
            * (1.0 - 0.5 * speech_r)
            * m_ctx
        )

        if force_level == "fatigue_dominant":
            level = "fatigue_dominant"
            self._high_since = None
            self._pending = None
            self._stable_level = level
        else:
            raw_level = self._map_level(s, feats.t)
            level = self._stabilize(raw_level, feats.t)

        est = StateEstimate(
            name="stress",
            value=float(s),
            scale="z",
            level=level,
            confidence=conf,
            coverage=cov,
            contributors=top,
            model="rule_v1",
        )
        self._last_estimate = est
        return est

    def _map_level(self, s: float, t: float) -> str:
        cfg = self.cfg
        if s < cfg.elevated_th:
            self._high_since = None
            return "low"
        if s < cfg.high_th:
            self._high_since = None
            return "elevated"
        # Candidate high — require temporal hold
        if self._high_since is None:
            self._high_since = t
        if t - self._high_since >= cfg.high_hold_s:
            return "high"
        return "elevated"

    def _stabilize(self, level: str, t: float) -> str:
        cfg = self.cfg
        if level in _FAIL_LEVELS:
            self._pending = None
            self._stable_level = level
            return level

        # Leaving high toward elevated/low: allow immediate drop (no hold)
        if self._stable_level == "high" and level in ("elevated", "low"):
            self._pending = None
            self._stable_level = level
            self._high_since = None
            return level

        if self._stable_level in _FAIL_LEVELS:
            self._stable_level = level
            self._pending = None
            return level

        if level == self._stable_level:
            self._pending = None
            return level

        if self._pending is None or self._pending.level != level:
            self._pending = _PendingLevel(level=level, count=1)
        else:
            self._pending.count += 1
        # label_stable_steps consecutive observations of the new level
        if self._pending.count >= cfg.label_stable_steps:
            self._stable_level = level
            self._pending = None
            return level
        return self._stable_level
