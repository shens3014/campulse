"""Single-frame AU activation, quality gates, valence, prototypes (§4.2, §4.8)."""

from __future__ import annotations

from collections import deque

import numpy as np

from affect.au_map import (
    AU_INDEX,
    AU_NAMES,
    AU_REGION,
    blendshapes_to_au,
    region_mask_for_au,
    sad_brow_score,
    smile_asymmetry,
)
from affect.config import AffectConfig
from affect.neutral import NeutralModel
from affect.types import AUFrame
from eye.types import FrameEyeState, LandmarkFrame


class ExpressionAnalyzer:
    def __init__(self, config: AffectConfig | None = None, neutral: NeutralModel | None = None):
        self.cfg = config or AffectConfig()
        self.neutral = neutral or NeutralModel(config=self.cfg)
        self._mar_hist: deque[tuple[float, float]] = deque()
        self._prev_act: np.ndarray | None = None
        self._prev_t: float | None = None
        self._prev_lower_sum: float | None = None
        self._yawn_since: float | None = None
        self._blink_mask_until: float = -1.0
        self._speech_until: float = -1.0

    def reset(self) -> None:
        self._mar_hist.clear()
        self._prev_act = None
        self._prev_t = None
        self._prev_lower_sum = None
        self._yawn_since = None
        self._blink_mask_until = -1.0
        self._speech_until = -1.0

    def analyze(
        self, lm: LandmarkFrame, eye: FrameEyeState, t: float
    ) -> tuple[AUFrame, dict]:
        """Return AUFrame + meta dict with valence, activity, speech, reasons, etc."""
        cfg = self.cfg
        reasons: list[str] = []
        upper_ok = lower_ok = eye_ok = False
        speech = False
        yawn = False

        if not eye.quality.valid:
            reasons.append("eye_invalid")
        if not eye.pose.ok:
            reasons.append("pose_bad")
        else:
            if abs(eye.pose.yaw) > cfg.pose_yaw_hard_deg or abs(eye.pose.pitch) > cfg.pose_pitch_hard_deg:
                reasons.append("pose_extreme")

        ipd = None
        if eye.extras is not None and eye.extras.ipd_px is not None:
            ipd = eye.extras.ipd_px
        if ipd is not None and ipd < cfg.min_ipd_px:
            reasons.append("face_too_small")

        # Speech via MAR rolling std
        mar = None if eye.extras is None else eye.extras.mar
        if mar is not None:
            self._mar_hist.append((t, float(mar)))
            while self._mar_hist and t - self._mar_hist[0][0] > cfg.mar_window_s:
                self._mar_hist.popleft()
            if len(self._mar_hist) >= 5:
                vals = np.array([m for _, m in self._mar_hist], dtype=float)
                if float(np.std(vals)) > cfg.mar_std_th:
                    speech = True
                    self._speech_until = t + cfg.speech_post_s
        if t <= self._speech_until:
            speech = True
        if speech:
            reasons.append("speech")

        # Yawn
        if mar is not None and mar > cfg.yawn_mar_th:
            if self._yawn_since is None:
                self._yawn_since = t
            elif t - self._yawn_since >= cfg.yawn_min_s:
                yawn = True
                reasons.append("yawn")
        else:
            self._yawn_since = None

        # Blink eye-periocular mask
        blink_phase = eye.blink.phase
        if blink_phase != "open":
            self._blink_mask_until = t + cfg.blink_eye_post_s
            reasons.append("blink")
        eye_peri_ok = t > self._blink_mask_until and blink_phase == "open"

        hard_fail = any(
            r in reasons for r in ("eye_invalid", "pose_extreme", "pose_bad")
        )
        if not hard_fail:
            upper_ok = True
            lower_ok = "face_too_small" not in reasons and not yawn
            if speech:
                lower_ok = False
            eye_ok = eye_peri_ok and upper_ok

        proxy = blendshapes_to_au(lm.blendshapes if lm is not None else None)
        if proxy is None:
            reasons.append("no_blendshapes")
            upper_ok = lower_ok = eye_ok = False

        # Occlusion suspect: lower AU sum jump without MAR change
        if proxy is not None and lower_ok:
            lower_idx = [AU_INDEX[n] for n, r in AU_REGION.items() if r == "lower"]
            lower_sum = float(np.sum(proxy.raw[lower_idx]))
            if self._prev_lower_sum is not None:
                if abs(lower_sum - self._prev_lower_sum) > cfg.occlusion_jump:
                    if mar is None or abs(mar - (self._mar_hist[-2][1] if len(self._mar_hist) > 1 else mar)) < 0.02:
                        reasons.append("occlusion_suspect")
                        lower_ok = False
            self._prev_lower_sum = lower_sum

        au = AUFrame(region_valid={"upper": upper_ok, "lower": lower_ok})
        meta: dict = {
            "reasons": reasons,
            "speech": speech,
            "yawn": yawn,
            "upper_ok": upper_ok,
            "lower_ok": lower_ok,
            "eye_ok": eye_ok,
            "expr_valence": None,
            "expr_valence_upper": None,
            "facial_activity": None,
            "proto": None,
            "act_dict": {},
        }

        if proxy is None:
            return au, meta

        yaw = eye.pose.yaw if eye.pose.ok else 0.0
        pitch = eye.pose.pitch if eye.pose.ok else 0.0
        au.raw = proxy.raw.copy()
        au.smile_l = proxy.smile_l
        au.smile_r = proxy.smile_r
        au.smile_asym = smile_asymmetry(proxy.smile_l, proxy.smile_r, cfg.epsilon)

        # Online fit / update
        low_expr = bool(np.all(proxy.raw < np.percentile(proxy.raw, 50) + 0.05))
        # Better: all AUs below their running notion — use simple mean threshold
        low_expr = bool(float(np.mean(proxy.raw)) < 0.15)
        self.neutral.observe_for_fit(
            proxy.raw, yaw, pitch, t, low_expression=low_expr and not speech and not yawn
        )
        if t - (self.neutral._session_t0 or t) > cfg.neutral_fit_s and not self.neutral._fitted_pose:
            self.neutral._fit_pose_online()

        act = self.neutral.activation(proxy.raw, yaw, pitch)
        # Blank invalid regions
        act_out = act.copy()
        for name in AU_NAMES:
            k = AU_INDEX[name]
            if not region_mask_for_au(name, upper_ok, lower_ok, eye_ok):
                act_out[k] = np.nan
        au.act = act_out

        face_calm = (
            upper_ok
            and lower_ok
            and not speech
            and not yawn
            and float(np.nanmean(np.nan_to_num(act_out, nan=0.0))) < 0.2
        )
        self.neutral.update_online(proxy.raw, yaw, pitch, t, face_calm=face_calm)

        act_dict: dict[str, float | None] = {}
        for name in AU_NAMES:
            v = act_out[AU_INDEX[name]]
            act_dict[name] = None if not np.isfinite(v) else float(v)
        meta["act_dict"] = act_dict

        # Facial activity
        if self._prev_act is not None and self._prev_t is not None:
            dt = max(t - self._prev_t, 1e-3)
            # only shared valid dims; exclude lower if speech now or then
            a0 = self._prev_act
            a1 = act_out
            mask = np.isfinite(a0) & np.isfinite(a1)
            if speech:
                for name, region in AU_REGION.items():
                    if region == "lower":
                        mask[AU_INDEX[name]] = False
            if mask.any():
                meta["facial_activity"] = float(np.sum(np.abs(a1[mask] - a0[mask])) / dt)
        self._prev_act = act_out.copy()
        self._prev_t = t

        meta["expr_valence"] = self._valence(act_dict, upper_only=False)
        meta["expr_valence_upper"] = self._valence(act_dict, upper_only=True)
        meta["proto"] = self._prototypes(act_dict, au.smile_asym)
        return au, meta

    def _valence(self, act: dict[str, float | None], *, upper_only: bool) -> float | None:
        cfg = self.cfg

        def g(name: str) -> float:
            v = act.get(name)
            return 0.0 if v is None else float(v)

        if upper_only:
            # Need at least some upper evidence
            if act.get("AU4") is None and act.get("AU1") is None and act.get("AU6") is None:
                return None
            sb = 0.0
            if act.get("AU1") is not None and act.get("AU2") is not None and act.get("AU4") is not None:
                if g("AU4") > cfg.sad_brow_au4_min:
                    vec = np.zeros(len(AU_INDEX))
                    vec[AU_INDEX["AU1"]] = g("AU1")
                    vec[AU_INDEX["AU2"]] = g("AU2")
                    sb = sad_brow_score(vec)
            p = cfg.w_duchenne * min(g("AU6"), 1.0)  # without AU12
            n = cfg.w_au4 * g("AU4") + cfg.w_sad_brow * sb
            return float(np.tanh(p - n))

        if act.get("AU12") is None and act.get("AU4") is None and act.get("AU15") is None:
            # try upper-only fallback
            return self._valence(act, upper_only=True)

        sb = 0.0
        if act.get("AU1") is not None and act.get("AU2") is not None and act.get("AU4") is not None:
            if g("AU4") > cfg.sad_brow_au4_min:
                vec = np.zeros(len(AU_INDEX))
                vec[AU_INDEX["AU1"]] = g("AU1")
                vec[AU_INDEX["AU2"]] = g("AU2")
                sb = sad_brow_score(vec)

        p = cfg.w_au12 * g("AU12") + cfg.w_duchenne * min(g("AU6"), g("AU12"))
        n = (
            cfg.w_au4 * g("AU4")
            + cfg.w_au15 * g("AU15")
            + cfg.w_sad_brow * sb
            + cfg.w_disgust * max(g("AU9"), g("AU10"))
            + cfg.w_au20 * g("AU20")
            + cfg.w_lip_press * g("AU23_24")
        )
        return float(np.tanh(p - n))

    def _prototypes(
        self, act: dict[str, float | None], smile_asym: float | None
    ) -> dict[str, float] | None:
        cfg = self.cfg

        def geom(names: list[str]) -> float | None:
            vals = []
            for n in names:
                v = act.get(n)
                if v is None:
                    return None
                vals.append(max(float(v), 1e-6))
            return float(np.exp(np.mean(np.log(vals))))

        out: dict[str, float] = {}
        happy = geom(["AU6", "AU12"])
        if happy is not None:
            out["happy"] = happy
        sad = geom(["AU1", "AU4", "AU15"])
        if sad is not None:
            out["sad"] = sad
        surprise = geom(["AU1", "AU2", "AU5", "AU25_26"])
        if surprise is not None:
            out["surprise"] = surprise
        fear = geom(["AU1", "AU2", "AU4", "AU5", "AU20"])
        if fear is not None:
            out["fear"] = fear
        anger = geom(["AU4", "AU5", "AU7", "AU23_24"])
        if anger is not None:
            out["anger"] = anger
        disgust = geom(["AU9", "AU10"])
        if disgust is not None:
            out["disgust"] = disgust
        if (
            smile_asym is not None
            and abs(smile_asym) > cfg.contempt_asym_th
            and act.get("AU12") is not None
            and act.get("AU14") is not None
        ):
            out["contempt"] = float(min(act["AU12"] or 0.0, act["AU14"] or 0.0))
        if not out:
            return None
        return out
