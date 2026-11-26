"""A2 fatigue / drowsiness — rule_v1 + optional personal KSS ridge."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fusion.baseline import PersonalBaseline
from fusion.config import FatigueConfig, FusionConfig
from fusion.model_fatigue import PersonalFatigueModel, fi_to_kss
from fusion.types import StateEstimate, WindowFeatures

# feature → (weight attr, direction sign): fatigue ↑ when feature ↑ → +1
RULE_FEATURES = [
    ("perclos", "weight_perclos", +1),
    ("blink_dur_mean", "weight_blink_dur_mean", +1),
    ("opening_s_mean", "weight_opening_s_mean", +1),
    ("long_closure_rate", "weight_long_closure_rate", +1),
    ("yawn_rate", "weight_yawn_rate", +1),
    ("nod_rate", "weight_nod_rate", +1),
    ("gaze_offscreen_ratio", "weight_gaze_offscreen_ratio", +1),
    ("blink_rate", "weight_blink_rate", +1),
]


@dataclass
class MicrosleepAlert:
    t: float
    closure_s: float


class FatigueModel:
    def __init__(
        self,
        config: FusionConfig | FatigueConfig | None = None,
        personal: PersonalFatigueModel | None = None,
    ):
        if isinstance(config, FusionConfig):
            self.cfg = config.fatigue
        else:
            self.cfg = config or FatigueConfig()
        self.personal = personal
        self._marked_since: float | None = None
        self._last_estimate: StateEstimate | None = None
        self._last_rule_fi: float | None = None
        self._disagree_sessions: int = 0
        self._session_disagree_flags: list[bool] = []

    def reset(self) -> None:
        self._marked_since = None
        self._last_estimate = None
        self._last_rule_fi = None
        self._session_disagree_flags.clear()

    def _rule_fi(
        self,
        feats: WindowFeatures,
        baseline: PersonalBaseline,
        *,
        hour: int | None = None,
    ) -> tuple[float | None, float, float, list[tuple[str, float]], str]:
        """Return (fi, conf, cov, contributors, level_or_status)."""
        cfg = self.cfg
        needed = [f for f, _, _ in RULE_FEATURES]
        if not baseline.ready(needed):
            return None, 0.0, 0.0, [], "warming_up"

        contribs: list[tuple[str, float, float]] = []
        coverages: list[float] = []
        for name, w_attr, sign in RULE_FEATURES:
            fv = feats.values.get(name)
            if fv is None or fv.value is None:
                continue
            coverages.append(fv.coverage)
            z = baseline.z(name, fv.value, hour=hour)
            if z is None:
                continue
            w = float(getattr(cfg, w_attr))
            contribs.append((name, sign * z * w, w))

        if len(contribs) < cfg.min_features:
            cov = float(np.mean(coverages)) if coverages else 0.0
            return None, 0.0, cov, [], "insufficient"

        w_sum = sum(w for _, _, w in contribs)
        fi = float(sum(c for _, c, _ in contribs) / max(w_sum, 1e-9))
        ranked = sorted(contribs, key=lambda x: abs(x[1]), reverse=True)[:3]
        top = [(n, float(c)) for n, c, _ in ranked]
        cov = float(np.mean(coverages)) if coverages else 0.0
        conf = float(
            np.clip(0.5 * cov + 0.5 * (len(contribs) / len(RULE_FEATURES)), 0.0, 1.0)
        )
        return fi, conf, cov, top, "ok"

    def _level_from_fi(self, fi: float, t: float) -> str:
        cfg = self.cfg
        if fi < cfg.mild_th:
            self._marked_since = None
            return "normal"
        if fi < cfg.marked_th:
            self._marked_since = None
            return "mild"
        if self._marked_since is None:
            self._marked_since = t
        if t - self._marked_since >= cfg.marked_hold_s:
            return "marked"
        return "mild"

    def _level_from_kss(self, kss: float, t: float) -> str:
        cfg = self.cfg
        if kss < cfg.kss_mild_th:
            self._marked_since = None
            return "normal"
        if kss < cfg.kss_marked_th:
            self._marked_since = None
            return "mild"
        if self._marked_since is None:
            self._marked_since = t
        if t - self._marked_since >= cfg.marked_hold_s:
            return "marked"
        return "mild"

    def estimate(
        self,
        feats: WindowFeatures,
        baseline: PersonalBaseline,
        *,
        hour: int | None = None,
    ) -> StateEstimate:
        cfg = self.cfg
        fi, conf, cov, top, status = self._rule_fi(feats, baseline, hour=hour)
        self._last_rule_fi = fi

        if status == "warming_up":
            est = StateEstimate(
                name="fatigue",
                value=None,
                scale="z",
                level="warming_up",
                confidence=0.0,
                coverage=0.0,
                contributors=[],
                model="rule_v1",
            )
            self._last_estimate = est
            return est
        if status == "insufficient" or fi is None:
            est = StateEstimate(
                name="fatigue",
                value=None,
                scale="z",
                level="insufficient",
                confidence=0.0,
                coverage=cov,
                contributors=[],
                model="rule_v1",
            )
            self._last_estimate = est
            return est

        use_personal = (
            cfg.prefer_personal
            and self.personal is not None
            and self.personal.enabled
            and self.personal.is_fitted
        )
        if use_personal:
            pred = self.personal.predict_with_contributors(feats)
            if pred is not None:
                kss_hat, ptop = pred
                kss_rule = fi_to_kss(fi)
                # Disagreement bookkeeping (window-level)
                if abs(kss_hat - 5) > 1.5 and abs(kss_rule - 5) > 1.5:
                    disagree = (kss_hat - 5) * (kss_rule - 5) < 0
                    self._session_disagree_flags.append(disagree)
                level = self._level_from_kss(kss_hat, feats.t)
                est = StateEstimate(
                    name="fatigue",
                    value=float(kss_hat),
                    scale="kss",
                    level=level,
                    confidence=conf,
                    coverage=cov,
                    contributors=ptop,
                    model="fatigue_ridge_v1",
                )
                self._last_estimate = est
                return est

        level = self._level_from_fi(fi, feats.t)
        value: float | None = fi
        scale = "z"
        if cfg.expose_kss_scale:
            value = fi_to_kss(fi)
            scale = "kss"
        est = StateEstimate(
            name="fatigue",
            value=value,
            scale=scale,
            level=level,
            confidence=conf,
            coverage=cov,
            contributors=top,
            model="rule_v1",
        )
        self._last_estimate = est
        return est

    def end_session_consistency_check(self) -> bool:
        """Return True if personal model was auto-disabled after disagreeing sessions."""
        if self.personal is None or not self.personal.enabled:
            self._session_disagree_flags.clear()
            return False
        flags = self._session_disagree_flags
        self._session_disagree_flags = []
        if not flags:
            return False
        frac = sum(1 for f in flags if f) / len(flags)
        if frac > self.cfg.personal_disagree_frac:
            self._disagree_sessions += 1
        else:
            self._disagree_sessions = 0
        if self._disagree_sessions >= self.cfg.personal_disable_after_sessions:
            self.personal.enabled = False
            return True
        return False

    def check_microsleep(
        self, blink_events: list[dict] | list, now: float
    ) -> MicrosleepAlert | None:
        """Immediate alert for single closure ≥ microsleep_s."""
        thr = self.cfg.microsleep_s
        for ev in blink_events:
            if isinstance(ev, dict):
                dur = float(ev.get("duration_s") or 0.0)
                t_end = float(ev.get("t_end") or now)
                kind = ev.get("kind", "")
            else:
                dur = float(getattr(ev, "duration_s", 0.0))
                t_end = float(getattr(ev, "t_end", now))
                kind = getattr(ev, "kind", "")
            if dur >= thr and kind in ("long_closure", "intentional", "blink", "partial"):
                if now - t_end <= 2.0:
                    return MicrosleepAlert(t=t_end, closure_s=dur)
        return None
