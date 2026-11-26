"""Multi-resolution sliding-window feature engine (§4.4 / appendix A)."""

from __future__ import annotations

import numpy as np

from eye.types import FrameEyeState
from fusion.artifacts import artifact_intervals
from fusion.config import FusionConfig, PhysioFeaturesConfig, WindowsConfig
from fusion.gated_hr import GatedHRTracker, gated_hrv, gated_respiration
from fusion.intervals import IntervalSet
from fusion.motion import compute_motion
from fusion.timeline import Timeline
from fusion.types import FeatureValue, TimelineEvent, WindowFeatures


def _fv(value: float | None, coverage: float, min_cov: float) -> FeatureValue:
    if coverage < min_cov:
        return FeatureValue(None, coverage)
    return FeatureValue(value, coverage)


def _mean(xs: list[float]) -> float | None:
    return float(np.mean(xs)) if xs else None


def _pct(xs: list[float], q: float) -> float | None:
    return float(np.percentile(xs, q)) if xs else None


def _slope_per_min(t: np.ndarray, y: np.ndarray) -> float | None:
    if len(t) < 5:
        return None
    m = np.isfinite(y)
    if m.sum() < 5:
        return None
    tt, yy = t[m], y[m]
    A = np.column_stack([tt, np.ones(len(tt))])
    try:
        coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
        return float(coef[0] * 60.0)  # per minute
    except np.linalg.LinAlgError:
        return None


def _detect_yawns(frames: list[FrameEyeState], cfg: WindowsConfig) -> list[tuple[float, float]]:
    events: list[tuple[float, float]] = []
    start: float | None = None
    for f in frames:
        mar = None if f.extras is None else f.extras.mar
        high = mar is not None and mar > cfg.yawn_mar_th
        if high and start is None:
            start = f.t
        elif not high and start is not None:
            dur = f.t - start
            if cfg.yawn_min_s <= dur <= cfg.yawn_max_s:
                events.append((start, f.t))
            start = None
    return events


def _detect_nods(frames: list[FrameEyeState], cfg: WindowsConfig) -> list[float]:
    """Pitch drop > nod_drop_deg within nod_drop_s, then recover within nod_recover_s."""
    nods: list[float] = []
    pitches = [(f.t, f.pose.pitch) for f in frames if f.pose.ok]
    i = 0
    while i < len(pitches) - 2:
        t0, p0 = pitches[i]
        # find max drop within nod_drop_s
        j = i + 1
        best = None
        while j < len(pitches) and pitches[j][0] - t0 <= cfg.nod_drop_s:
            drop = p0 - pitches[j][1]
            if drop >= cfg.nod_drop_deg:
                best = j
            j += 1
        if best is None:
            i += 1
            continue
        t_low, p_low = pitches[best]
        # recover
        k = best + 1
        recovered = False
        while k < len(pitches) and pitches[k][0] - t_low <= cfg.nod_recover_s:
            if pitches[k][1] >= p0 - 3.0:
                recovered = True
                break
            k += 1
        if recovered:
            nods.append(t_low)
            i = k
        else:
            i = best + 1
    return nods


def _blink_events_in_window(
    frames: list[FrameEyeState],
    timeline_events: list[TimelineEvent],
    t0: float,
    t1: float,
) -> list[dict]:
    out: list[dict] = []
    for e in timeline_events:
        if e.kind != "blink":
            continue
        te = float(e.payload.get("t_end", e.t))
        if t0 <= te < t1:
            out.append(e.payload | {"t_end": te, "t_start": float(e.payload.get("t_start", e.t))})
    # Fallback from frame flags
    if not out:
        for f in frames:
            if t0 <= f.t < t1 and f.blink.blink_completed and f.blink.last_blink_duration_s:
                out.append(
                    {
                        "t_start": f.t - f.blink.last_blink_duration_s,
                        "t_end": f.t,
                        "duration_s": f.blink.last_blink_duration_s,
                        "kind": "blink",
                        "opening_s": None,
                        "min_openness": None,
                    }
                )
            elif t0 <= f.t < t1 and f.blink.long_closure and f.blink.phase == "open":
                out.append(
                    {
                        "t_start": f.t - 0.6,
                        "t_end": f.t,
                        "duration_s": 0.6,
                        "kind": "long_closure",
                        "opening_s": None,
                        "min_openness": None,
                    }
                )
    return out


def _offscreen_ratio(frames: list[FrameEyeState], calibrated: bool) -> tuple[float | None, float]:
    if not frames:
        return None, 0.0
    n = 0
    off = 0
    for f in frames:
        if not f.quality.valid:
            continue
        n += 1
        if calibrated and f.gaze.screen_xy is not None:
            x, y = f.gaze.screen_xy
            if x < -0.1 or x > 1.1 or y < -0.1 or y > 1.1:
                off += 1
        else:
            if f.gaze.direction not in ("center", "up", "down"):
                off += 1
    if n == 0:
        return None, 0.0
    return off / n, n / max(len(frames), 1)


def _bcea(frames: list[FrameEyeState]) -> tuple[float | None, float]:
    """BCEA 68% contour: 2 k π σx σy √(1-ρ²), k=1.14 (§9.1)."""
    pts = []
    for f in frames:
        if not f.quality.valid:
            continue
        if f.gaze.screen_xy is not None:
            pts.append(f.gaze.screen_xy)
        elif f.gaze.iris_rel is not None:
            pts.append(f.gaze.iris_rel)
    cov_frac = len(pts) / max(len(frames), 1)
    if len(pts) < 10:
        return None, cov_frac
    arr = np.asarray(pts, dtype=float)
    sx, sy = float(np.std(arr[:, 0])), float(np.std(arr[:, 1]))
    if sx < 1e-12 or sy < 1e-12:
        return 0.0, cov_frac
    rho = float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1])
    if not np.isfinite(rho):
        rho = 0.0
    rho = float(np.clip(rho, -0.999, 0.999))
    k = 1.14
    return float(2.0 * k * np.pi * sx * sy * np.sqrt(1.0 - rho * rho)), cov_frac


def _pupil_residual(frames: list[FrameEyeState]) -> tuple[float | None, float]:
    """Linear residual of pupil_ratio vs face_roi_luma (§9.2 experimental)."""
    pupils, lumas = [], []
    for f in frames:
        if not f.quality.valid or not f.pupil.ok:
            continue
        ratios = [r for r in (f.pupil.ratio_l, f.pupil.ratio_r) if r is not None]
        luma = f.quality.face_roi_luma
        if f.extras is not None and f.extras.face_roi_luma is not None:
            luma = f.extras.face_roi_luma
        if not ratios or luma is None:
            continue
        pupils.append(float(np.mean(ratios)))
        lumas.append(float(luma))
    cov = len(pupils) / max(len(frames), 1)
    if len(pupils) < 20:
        return None, cov
    x = np.asarray(lumas, dtype=float)
    y = np.asarray(pupils, dtype=float)
    A = np.column_stack([x, np.ones(len(x))])
    try:
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - (A @ coef)
        return float(np.mean(resid)), cov
    except np.linalg.LinAlgError:
        return None, cov


def _direction_switch_rate(frames: list[FrameEyeState], dur_s: float) -> tuple[float | None, float]:
    dirs = [f.gaze.direction for f in frames if f.quality.valid and f.gaze.direction != "unknown"]
    if len(dirs) < 2 or dur_s <= 0:
        return None, 0.0
    switches = sum(1 for a, b in zip(dirs, dirs[1:]) if a != b)
    return 60.0 * switches / dur_s, len(dirs) / max(len(frames), 1)


def _rule_ratio(by_rule: dict[str, IntervalSet] | None, names: list[str], t0: float, t1: float) -> float:
    if not by_rule or t1 <= t0:
        return 0.0
    merged = IntervalSet()
    for n in names:
        s = by_rule.get(n)
        if s is not None:
            merged = merged.union(s)
    return float(merged.coverage(t0, t1))


class WindowFeatureEngine:
    def __init__(self, config: FusionConfig | WindowsConfig | None = None):
        if isinstance(config, FusionConfig):
            self.cfg = config
            self.wcfg = config.windows
            self.gating = config.gating
            self.physio = config.physio
        else:
            self.cfg = None
            self.wcfg = config or WindowsConfig()
            from fusion.config import GatingConfig

            self.gating = GatingConfig()
            self.physio = PhysioFeaturesConfig()
        self._hr_tracker = GatedHRTracker(self.gating if self.cfg is None else self.cfg)
        self._last_step_t: float | None = None
        self._hr_hist: list[tuple[float, float]] = []  # (t, hr) for slope
        self._blink_dur_hist: list[tuple[float, float]] = []
        self._last_rr_reasons: list[str] = []

    def reset(self) -> None:
        self._hr_tracker.reset()
        self._last_step_t = None
        self._hr_hist.clear()
        self._blink_dur_hist.clear()

    def step(
        self,
        timeline: Timeline,
        now: float,
        *,
        mask: IntervalSet | None = None,
        force: bool = False,
    ) -> WindowFeatures | None:
        wcfg = self.wcfg
        if not force:
            if self._last_step_t is not None and now - self._last_step_t < wcfg.step_s - 1e-6:
                return None
        self._last_step_t = now
        min_cov = wcfg.min_feature_coverage
        values: dict[str, FeatureValue] = {}

        # ---- windows ----
        eye10 = timeline.eye_slice(now - wcfg.w10_s, now).frames
        eye30 = timeline.eye_slice(now - wcfg.w30_s, now).frames
        eye60 = timeline.eye_slice(now - wcfg.w60_s, now).frames
        eye300 = timeline.eye_slice(now - wcfg.w300_s, now).frames
        bvp10 = timeline.bvp_slice(now - wcfg.w10_s, now)
        bvp60 = timeline.bvp_slice(now - wcfg.w60_s, now)

        report = None
        if mask is None:
            report = artifact_intervals(
                eye60 or eye30 or eye10,
                config=self.cfg or self.gating,
                blink_events=[e for e in timeline.events if e.kind == "blink"],
                timeline_events=timeline.events,
            )
            mask = report.mask

        # w10: gated HR
        if len(bvp10) >= 30:
            g = self._hr_tracker.estimate(bvp10, mask, t_end=now, window_s=wcfg.w10_s)
            values["hr_gated"] = _fv(g.hr, g.coverage, min_cov)
            values["sqi_gated"] = _fv(g.sqi, g.coverage, min_cov)
            values["gated_coverage"] = FeatureValue(g.coverage, 1.0)
            if g.hr is not None:
                self._hr_hist.append((now, g.hr))
                self._hr_hist = [(t, h) for t, h in self._hr_hist if now - t <= wcfg.w300_s]
        else:
            values["hr_gated"] = FeatureValue(None, 0.0)
            values["sqi_gated"] = FeatureValue(None, 0.0)
            values["gated_coverage"] = FeatureValue(None, 0.0)

        # w60 HRV + respiration
        physio = self.physio
        rr_win = max(wcfg.w60_s, float(physio.rr_window_s))
        bvp_rr = timeline.bvp_slice(now - rr_win, now) if rr_win > wcfg.w60_s else bvp60
        self._last_rr_reasons = []
        if len(bvp60) >= 60:
            hrv = gated_hrv(bvp60, mask, self.cfg or self.gating, t_end=now, window_s=wcfg.w60_s)
            values["rmssd"] = _fv(hrv.rmssd, hrv.coverage, min_cov)
            values["sdnn"] = _fv(hrv.sdnn, hrv.coverage, min_cov)
            if physio.enable_pnn50:
                values["pnn50"] = _fv(hrv.pnn50, hrv.coverage, min_cov)
            if physio.enable_lf_hf_feature:
                # lf_hf already gated inside gated_hrv; still require coverage key
                values["lf_hf"] = _fv(hrv.lf_hf, hrv.coverage, max(min_cov, 0.85))
            values["hrv_n_clean_ibi"] = FeatureValue(float(hrv.n_clean_ibi), 1.0)
            values["hrv_coverage"] = FeatureValue(hrv.coverage, 1.0)

            if physio.enable_respiration:
                t0_rr = now - rr_win
                by_rule = None if report is None else report.by_rule
                speech_ratio = _rule_ratio(by_rule, ["speech"], t0_rr, now) if by_rule else None
                motion_ratio = (
                    _rule_ratio(
                        by_rule,
                        ["head_rotation", "face_translation", "eye_movement"],
                        t0_rr,
                        now,
                    )
                    if by_rule
                    else None
                )
                rr = gated_respiration(
                    bvp_rr if len(bvp_rr) else bvp60,
                    mask,
                    self.cfg or physio,
                    t_end=now,
                    window_s=rr_win,
                    clean_ibi_s=hrv.clean_ibi_s,
                    speech_ratio=speech_ratio,
                    motion_ratio=motion_ratio,
                )
                self._last_rr_reasons = list(rr.reasons)
                values["breathing_rate"] = _fv(rr.breathing_rate_bpm, rr.coverage, min_cov)
        else:
            values["rmssd"] = FeatureValue(None, 0.0)
            values["sdnn"] = FeatureValue(None, 0.0)
            if physio.enable_pnn50:
                values["pnn50"] = FeatureValue(None, 0.0)
            if physio.enable_lf_hf_feature:
                values["lf_hf"] = FeatureValue(None, 0.0)
            if physio.enable_respiration:
                values["breathing_rate"] = FeatureValue(None, 0.0)

        # Blink / PERCLOS from w60
        valid60 = [f for f in eye60 if f.quality.valid]
        cov60 = len(valid60) / max(len(eye60), 1) if eye60 else 0.0
        perclos = None
        if valid60:
            perclos = valid60[-1].blink.perclos
            if perclos is None:
                closed = sum(
                    1
                    for f in valid60
                    if f.blink.openness is not None and f.blink.openness < 0.2
                )
                perclos = closed / len(valid60)
        blink_evs = _blink_events_in_window(eye60, timeline.events, now - wcfg.w60_s, now)
        durs = [float(e["duration_s"]) for e in blink_evs if e.get("duration_s") is not None]
        openings = [
            float(e["opening_s"])
            for e in blink_evs
            if e.get("opening_s") is not None and np.isfinite(e["opening_s"])
        ]
        partial = sum(1 for e in blink_evs if e.get("kind") == "partial")
        longs = sum(1 for e in blink_evs if e.get("kind") in ("long_closure", "intentional"))
        blink_rate = 60.0 * len(durs) / wcfg.w60_s if eye60 else None
        # Prefer live blink_rate from last frame when available
        if valid60 and valid60[-1].blink.blink_rate_per_min is not None:
            blink_rate = valid60[-1].blink.blink_rate_per_min

        values["perclos"] = _fv(perclos, cov60, min_cov)
        values["blink_rate"] = _fv(blink_rate, cov60, min_cov)
        values["blink_dur_mean"] = _fv(_mean(durs), cov60 if durs else 0.0, min_cov)
        values["blink_dur_p90"] = _fv(_pct(durs, 90), cov60 if durs else 0.0, min_cov)
        values["opening_s_mean"] = _fv(_mean(openings), cov60 if openings else 0.0, min_cov)
        values["partial_blink_ratio"] = _fv(
            (partial / len(blink_evs)) if blink_evs else 0.0,
            cov60 if blink_evs else 0.0,
            min_cov,
        )
        values["long_closure_rate"] = _fv(60.0 * longs / wcfg.w60_s if eye60 else None, cov60, min_cov)

        if durs:
            self._blink_dur_hist.append((now, float(np.mean(durs))))
            self._blink_dur_hist = [
                (t, d) for t, d in self._blink_dur_hist if now - t <= wcfg.w300_s
            ]

        # Head pitch mean w60
        pitches = [f.pose.pitch for f in valid60 if f.pose.ok]
        values["head_pitch_mean"] = _fv(_mean(pitches), cov60 if pitches else 0.0, min_cov)

        # w30 gaze / motion
        valid30 = [f for f in eye30 if f.quality.valid]
        cov30 = len(valid30) / max(len(eye30), 1) if eye30 else 0.0
        calibrated = any(f.gaze.screen_xy is not None for f in valid30)
        off, off_cov = _offscreen_ratio(eye30, calibrated)
        values["gaze_offscreen_ratio"] = _fv(off, off_cov, min_cov)
        bcea, bcea_cov = _bcea(eye30)
        values["gaze_bcea"] = _fv(bcea, bcea_cov, min_cov)
        sw, sw_cov = _direction_switch_rate(eye30, wcfg.w30_s)
        values["direction_switch_rate"] = _fv(sw, sw_cov, min_cov)

        if eye30:
            motion = compute_motion(eye30, self.cfg or self.gating)
            speeds = motion.omega_deg_s[np.isfinite(motion.omega_deg_s)]
            values["head_speed_mean"] = _fv(
                float(np.mean(speeds)) if len(speeds) else None,
                cov30,
                min_cov,
            )
        else:
            values["head_speed_mean"] = FeatureValue(None, 0.0)

        dists = [
            f.extras.distance_cm
            for f in valid30
            if f.extras is not None and f.extras.distance_cm is not None
        ]
        values["distance_cm"] = _fv(_mean(dists), cov30 if dists else 0.0, min_cov)

        # Experimental A4 pupil residual (needs experimental pupil on)
        pr, pr_cov = _pupil_residual(eye30)
        values["pupil_resid"] = _fv(pr, pr_cov, min_cov)

        # Fixation duration mean from event labels (experimental)
        fix_durs: list[float] = []
        seg_start = None
        for f in eye30:
            if f.event.label == "fixation":
                if seg_start is None:
                    seg_start = f.t
            else:
                if seg_start is not None:
                    fix_durs.append(f.t - seg_start)
                    seg_start = None
        values["fixation_dur_mean"] = _fv(
            float(np.mean(fix_durs)) if fix_durs else None,
            cov30 if fix_durs else 0.0,
            min_cov,
        )

        # w300 rates / slopes
        valid300 = [f for f in eye300 if f.quality.valid]
        cov300 = len(valid300) / max(len(eye300), 1) if eye300 else 0.0
        yawns = _detect_yawns(eye300, wcfg)
        nods = _detect_nods(eye300, wcfg)
        # rates per 5 minutes
        span = max(wcfg.w300_s, 1.0)
        values["yawn_rate"] = _fv(len(yawns) * (300.0 / span), cov300, min_cov)
        values["nod_rate"] = _fv(len(nods) * (300.0 / span), cov300, min_cov)

        if self._blink_dur_hist:
            bt = np.array([t for t, _ in self._blink_dur_hist], dtype=float)
            bd = np.array([d for _, d in self._blink_dur_hist], dtype=float)
            values["blink_dur_slope"] = _fv(_slope_per_min(bt, bd), cov300, min_cov)
        else:
            values["blink_dur_slope"] = FeatureValue(None, 0.0)

        if self._hr_hist:
            ht = np.array([t for t, _ in self._hr_hist], dtype=float)
            hh = np.array([h for _, h in self._hr_hist], dtype=float)
            values["hr_slope"] = _fv(_slope_per_min(ht, hh), 1.0 if len(hh) >= 5 else 0.0, min_cov)
        else:
            values["hr_slope"] = FeatureValue(None, 0.0)

        # Affect features (A9) — empty if no affect frames on timeline
        affect_vals = _affect_window_features(
            timeline,
            now,
            wcfg,
            min_cov,
            affect_cfg=None if self.cfg is None else getattr(self.cfg, "affect", None),
            eye30=eye30,
        )
        values.update(affect_vals)

        return WindowFeatures(t=now, values=values)


def _affect_window_features(
    timeline: Timeline,
    now: float,
    wcfg: WindowsConfig,
    min_cov: float,
    *,
    affect_cfg=None,
    eye30: list | None = None,
) -> dict[str, FeatureValue]:
    """Compute A9 window features; returns empty-ish nulls when no affect data."""
    from affect.au_map import AU_INDEX
    from affect.config import AffectConfig

    cfg = affect_cfg or AffectConfig()
    out: dict[str, FeatureValue] = {}
    aff30 = timeline.affect_slice(now - wcfg.w30_s, now)
    aff60 = timeline.affect_slice(now - wcfg.w60_s, now)
    ev60 = timeline.affect_events_slice(now - wcfg.w60_s, now)

    def _empty_keys():
        names = [
            "expr_valence_mean",
            "expr_valence_upper_mean",
            "expr_pos_ratio",
            "expr_neg_ratio",
            "smile_rate",
            "smile_ratio",
            "duchenne_ratio",
            "smile_peak_mean",
            "smile_asym_mean",
            "frown_effort_ratio",
            "frown_neg_ratio",
            "sad_brow_ratio",
            "nose_wrinkle_rate",
            "lip_press_ratio",
            "facial_activity_med",
            "au_total_var",
            "upper_valid_ratio",
            "lower_valid_ratio",
            "speech_ratio",
            "cls_valence_mean",
            "cls_arousal_mean",
        ]
        return {n: FeatureValue(None, 0.0) for n in names}

    if not aff30 and not aff60:
        return _empty_keys()

    # Coverage helpers
    n30 = max(len(aff30), 1)
    upper_ok = [f for f in aff30 if f.au.region_valid.get("upper")]
    lower_ok = [f for f in aff30 if f.au.region_valid.get("lower")]
    speech_n = sum(1 for f in aff30 if f.speech)
    out["upper_valid_ratio"] = _fv(len(upper_ok) / n30, 1.0, min_cov)
    out["lower_valid_ratio"] = _fv(len(lower_ok) / n30, 1.0, min_cov)
    out["speech_ratio"] = _fv(speech_n / n30, 1.0, min_cov)

    vals = [f.expr_valence for f in aff30 if f.expr_valence is not None]
    cov_v = len(vals) / n30
    out["expr_valence_mean"] = _fv(_mean(vals), cov_v, min_cov)
    if vals:
        out["expr_pos_ratio"] = _fv(sum(1 for v in vals if v > 0.2) / len(vals), cov_v, min_cov)
        out["expr_neg_ratio"] = _fv(sum(1 for v in vals if v < -0.2) / len(vals), cov_v, min_cov)
    else:
        out["expr_pos_ratio"] = FeatureValue(None, 0.0)
        out["expr_neg_ratio"] = FeatureValue(None, 0.0)

    uvals = [f.expr_valence_upper for f in aff30 if f.expr_valence_upper is not None]
    out["expr_valence_upper_mean"] = _fv(_mean(uvals), len(uvals) / n30, min_cov)

    acts = [f.facial_activity for f in aff30 if f.facial_activity is not None]
    out["facial_activity_med"] = _fv(
        float(np.median(acts)) if acts else None, len(acts) / n30, min_cov
    )

    # AU total variance on valid activations
    au_rows = []
    for f in aff30:
        if f.au.act is None:
            continue
        row = f.au.act
        if np.isfinite(row).sum() >= 5:
            au_rows.append(np.nan_to_num(row, nan=0.0))
    if len(au_rows) >= 5:
        arr = np.asarray(au_rows, dtype=float)
        out["au_total_var"] = _fv(float(np.sum(np.var(arr, axis=0))), len(au_rows) / n30, min_cov)
    else:
        out["au_total_var"] = FeatureValue(None, 0.0)

    # Events over w60
    dur60 = max(wcfg.w60_s, 1e-6)
    n60 = max(len(aff60), 1)
    smiles = [e for e in ev60 if e.kind == "smile"]
    duchennes = [e for e in ev60 if e.kind == "duchenne_smile"]
    smile_time = sum(max(0.0, e.t_end - e.t_start) for e in smiles + duchennes)
    out["smile_rate"] = _fv(60.0 * len(smiles + duchennes) / dur60, len(aff60) / n60 if aff60 else 0.0, min_cov)
    out["smile_ratio"] = _fv(smile_time / dur60, len(aff60) / n60 if aff60 else 0.0, min_cov)
    if smiles + duchennes:
        out["duchenne_ratio"] = _fv(
            len(duchennes) / max(len(smiles) + len(duchennes), 1),
            1.0,
            min_cov,
        )
        peaks = [e.peak for e in smiles + duchennes]
        asy = [e.asym for e in smiles + duchennes if e.asym is not None]
        out["smile_peak_mean"] = _fv(_mean(peaks), 1.0, min_cov)
        out["smile_asym_mean"] = _fv(_mean(asy) if asy else None, 1.0 if asy else 0.0, min_cov)
    else:
        out["duchenne_ratio"] = _fv(0.0, len(aff60) / n60 if aff60 else 0.0, min_cov)
        out["smile_peak_mean"] = FeatureValue(None, 0.0)
        out["smile_asym_mean"] = FeatureValue(None, 0.0)

    # Frown effort vs neg using eye offscreen + companion AUs on frames
    frowns = [e for e in ev60 if e.kind == "frown"]
    off = None
    if eye30:
        off, _ = _offscreen_ratio(eye30, any(f.gaze.screen_xy is not None for f in eye30))
    effort_t = 0.0
    neg_t = 0.0
    for e in frowns:
        dur = max(0.0, e.t_end - e.t_start)
        # Look at affect frames during frown for companion AUs
        segs = [f for f in aff60 if e.t_start <= f.t <= e.t_end and f.au.act is not None]
        companion_high = False
        for f in segs:
            act = f.au.act
            for name in ("AU15", "AU9", "AU10", "AU23_24"):
                v = act[AU_INDEX[name]]
                if np.isfinite(v) and v > cfg.frown_neg_au_th:
                    companion_high = True
                    break
            if companion_high:
                break
        onscreen = off is None or off < cfg.frown_offscreen_th
        if onscreen and not companion_high:
            effort_t += dur
            e.subtype = "effort"
        else:
            neg_t += dur
            e.subtype = "neg"
    out["frown_effort_ratio"] = _fv(effort_t / dur60, len(aff60) / n60 if aff60 else 0.0, min_cov)
    out["frown_neg_ratio"] = _fv(neg_t / dur60, len(aff60) / n60 if aff60 else 0.0, min_cov)

    sad = [e for e in ev60 if e.kind == "sad_brow"]
    sad_t = sum(max(0.0, e.t_end - e.t_start) for e in sad)
    out["sad_brow_ratio"] = _fv(sad_t / dur60, len(aff60) / n60 if aff60 else 0.0, min_cov)
    nw = [e for e in ev60 if e.kind == "nose_wrinkle"]
    out["nose_wrinkle_rate"] = _fv(60.0 * len(nw) / dur60, len(aff60) / n60 if aff60 else 0.0, min_cov)
    lp = [e for e in ev60 if e.kind == "lip_press"]
    lp_t = sum(max(0.0, e.t_end - e.t_start) for e in lp)
    out["lip_press_ratio"] = _fv(lp_t / dur60, len(aff60) / n60 if aff60 else 0.0, min_cov)

    cls_v = [f.cls["valence"] for f in aff30 if f.cls and "valence" in f.cls]
    cls_a = [f.cls["arousal"] for f in aff30 if f.cls and "arousal" in f.cls]
    out["cls_valence_mean"] = _fv(_mean(cls_v), len(cls_v) / n30, min_cov)
    out["cls_arousal_mean"] = _fv(_mean(cls_a), len(cls_a) / n30, min_cov)
    return out
