"""Centralized fusion-layer parameters."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from affect.config import AffectConfig


@dataclass
class CaptureConfig:
    width: int = 1280
    height: int = 720
    rppg_queue_size: int = 5
    warmup_drop_frames: int = 10
    exposure_jump_gray: float = 15.0


@dataclass
class RppgConfig:
    model_name: str = "FacePhys.rlap"
    pull_interval_s: float = 1.0
    display_window_s: float = 10.0
    latency_warn_s: float = 2.0
    face_detection_threads: int = 2
    face_resampling_threads: int = 2


@dataclass
class TimelineConfig:
    keep_s: float = 300.0


@dataclass
class GatingConfig:
    """A1 artifact gating (§6.3–6.5). Dilation defaults are provisional until §6.7."""

    # Rule switches (ablation / eval_gating)
    enable_blink: bool = True
    enable_long_closure: bool = True
    enable_quality: bool = True
    enable_head_rotation: bool = True
    enable_face_translation: bool = True
    enable_eye_movement: bool = True
    enable_speech: bool = True
    enable_exposure: bool = True
    enable_rppg_no_face: bool = True

    # Dilations (pre, post) seconds
    blink_pre_s: float = 0.10
    blink_post_s: float = 0.20
    long_closure_pre_s: float = 0.10
    long_closure_post_s: float = 0.30
    quality_pre_s: float = 0.0
    quality_post_s: float = 0.20
    head_rotation_pre_s: float = 0.10
    head_rotation_post_s: float = 0.30
    face_translation_pre_s: float = 0.10
    face_translation_post_s: float = 0.30
    eye_movement_pre_s: float = 0.07
    eye_movement_post_s: float = 0.10
    speech_pre_s: float = 0.0
    speech_post_s: float = 0.20
    exposure_pre_s: float = 0.0
    exposure_post_s: float = 0.80
    rppg_no_face_pre_s: float = 0.0
    rppg_no_face_post_s: float = 0.30

    # Thresholds
    head_omega_deg_s: float = 20.0
    face_speed_canthal_per_s: float = 0.5
    iris_speed_th: float = 2.0
    mar_std_th: float = 0.05
    mar_window_s: float = 1.0
    exposure_jump_gray: float = 15.0
    pose_median_frames: int = 3

    # HR / HRV gating
    hr_window_s: float = 10.0
    hrv_window_s: float = 60.0
    min_coverage: float = 0.7
    stale_max_s: float = 5.0
    interp_max_gap_s: float = 0.5
    hrv_min_ibi: int = 30
    hrv_lfhf_min_coverage: float = 0.85
    fps: float = 30.0
    bandpass_low_hz: float = 0.5
    bandpass_high_hz: float = 3.0


@dataclass
class WindowsConfig:
    step_s: float = 5.0
    w10_s: float = 10.0
    w30_s: float = 30.0
    w60_s: float = 60.0
    w300_s: float = 300.0
    min_feature_coverage: float = 0.6
    yawn_mar_th: float = 0.6
    yawn_min_s: float = 1.5
    yawn_max_s: float = 8.0
    nod_drop_deg: float = 10.0
    nod_drop_s: float = 1.0
    nod_recover_s: float = 2.0


@dataclass
class PhysioFeaturesConfig:
    """Respiration + extended HRV window features (docs/respiration_hrv_design.md)."""

    enable_respiration: bool = True
    enable_pnn50: bool = True
    enable_lf_hf_feature: bool = True

    # Respiration
    rr_method: str = "rsa_welch"  # rsa_welch | heartpy | bvp_welch | auto
    rr_window_s: float = 60.0
    rr_band_low_hz: float = 0.1
    rr_band_high_hz: float = 0.5
    rr_min_bpm: float = 6.0
    rr_max_bpm: float = 30.0
    rr_resample_hz: float = 4.0
    rr_min_coverage: float = 0.85
    rr_min_ibi: int = 40
    rr_min_peak_frac: float = 0.25
    rr_max_speech_ratio: float = 0.25
    rr_max_motion_ratio: float = 0.30
    rr_allow_bvp_fallback: bool = False

    # pNN50
    pnn50_threshold_ms: float = 50.0
    pnn50_min_pairs: int = 15


@dataclass
class BaselineConfig:
    baseline_s: float = 180.0
    baseline_max_windows: int = 2000
    min_cross_session_windows: int = 200
    min_bucket_windows: int = 30
    epsilon: float = 1e-6
    z_clip: float = 4.0


@dataclass
class FatigueConfig:
    """A2 rule-index weights (§7.2). HR/RMSSD excluded in stage-1."""

    weight_perclos: float = 0.25
    weight_blink_dur_mean: float = 0.15
    weight_opening_s_mean: float = 0.15
    weight_long_closure_rate: float = 0.15
    weight_yawn_rate: float = 0.10
    weight_nod_rate: float = 0.10
    weight_gaze_offscreen_ratio: float = 0.05
    weight_blink_rate: float = 0.05
    mild_th: float = 1.0
    marked_th: float = 2.0
    marked_hold_s: float = 120.0
    microsleep_s: float = 1.0
    kss_interval_s: float = 600.0
    kss_timeout_s: float = 10.0
    min_features: int = 3
    # Personal ridge (docs/fatigue_personal_design.md)
    prefer_personal: bool = True
    expose_kss_scale: bool = False
    kss_mild_th: float = 6.0
    kss_marked_th: float = 8.0
    personal_disagree_frac: float = 0.5
    personal_disable_after_sessions: int = 3


@dataclass
class StressConfig:
    """A10 stress rule-index weights (docs/stress_design.md §5). Research prototype — not diagnostic."""

    enabled_by_default: bool = False

    # Stage-1 rule weights (provisional)
    weight_arousal_physio: float = 0.35
    weight_rmssd: float = 0.20  # sign − on z (low RMSSD → high S)
    weight_lf_hf: float = 0.15  # sign +
    weight_pnn50: float = 0.10  # sign −
    weight_hr_gated: float = 0.10  # extra HR; overlaps physio — keep low
    weight_valence: float = 0.15  # sign − on valence_z; skipped if affect off
    weight_head_speed: float = 0.05  # sign +

    # Levels (z units)
    elevated_th: float = 0.7
    high_th: float = 1.5
    high_hold_s: float = 30.0
    label_stable_steps: int = 2

    # Fail-visible / gating
    min_features: int = 3
    hrv_ready_s: float = 60.0
    speech_ratio_partial: float = 0.4
    speech_ratio_block: float = 0.8
    offscreen_away_th: float = 0.7
    min_gated_coverage: float = 0.5

    # Context modifiers
    fatigue_mild_scale: float = 0.5
    fatigue_marked_block: bool = True
    pleasant_activated_scale: float = 0.4
    effort_task_scale: float = 0.7
    tense_distracted_boost: float = 1.1

    # Probes
    sam_stress_interval_s: float = 900.0
    sam_stress_timeout_s: float = 10.0
    pss_after_protocol: bool = True

    # Personal model (S4; config reserved)
    ridge_alpha: float = 1.0
    min_labeled_windows: int = 120
    min_protocol_sessions: int = 6
    enable_rho: float = 0.40
    enable_sign_agree_frac: float = 0.70


@dataclass
class HealthConfig:
    """A3 eye-health assistant (§8)."""

    blink_window_s: float = 300.0
    low_blink_rate_min: float = 6.0
    low_blink_baseline_frac: float = 0.5
    partial_blink_ratio_th: float = 0.5
    screen_streak_s: float = 20.0 * 60.0  # 20 min
    rest_confirm_s: float = 20.0
    rest_nudge_s: float = 5.0 * 60.0
    leave_clear_s: float = 5.0
    near_cm: float = 40.0
    near_hold_s: float = 30.0
    posture_pitch_th: float = -15.0
    posture_roll_th: float = 15.0
    posture_hold_s: float = 120.0
    low_fps: float = 5.0
    sample_fps: float = 30.0
    sample_every_s: float = 120.0
    sample_dur_s: float = 30.0
    sleep_after_no_face_s: float = 300.0
    sleep_fps: float = 1.0
    retention_days: int = 30
    screen_margin: float = 0.10
    pitch_screen_tol_deg: float = 10.0


@dataclass
class LoadConfig:
    """A4 engagement / cognitive load (§9). Stage-1 equal weights."""

    # Engagement E (↑ = more engaged)
    weight_onscreen: float = 1.0  # derived from 1 - gaze_offscreen_ratio
    weight_gaze_bcea: float = 1.0  # lower BCEA → higher E (sign -1)
    weight_direction_switch: float = 1.0  # lower → higher E
    weight_head_speed: float = 1.0  # lower → higher E
    # Load / arousal L
    weight_hr_gated: float = 1.0
    weight_rmssd: float = 1.0  # lower RMSSD → higher L
    weight_blink_rate_load: float = 1.0  # lower blink → higher L in visual tasks
    weight_pupil_resid: float = 0.4  # experimental
    weight_fixation_dur: float = 0.4  # experimental
    high_th: float = 0.5  # |composite z| threshold for high/low
    offscreen_away_th: float = 0.7
    min_features_e: int = 2
    min_features_l: int = 1
    # task_protocol defaults
    block_s: float = 180.0
    recovery_s: float = 120.0
    stim_isi_s: float = 2.5
    include_video: bool = False
    gray_bg: tuple[int, int, int] = (128, 128, 128)


@dataclass
class AOIConfig:
    """A5 heatmap / AOI (§10)."""

    idt_dispersion_mult: float = 1.5  # * error radius r (px)
    idt_min_duration_s: float = 0.2
    heatmap_alpha: float = 0.5
    drift_warn_mult: float = 1.5  # warn if session drift > mult * r
    calib_max_err_deg: float = 6.0  # refuse above; degrade grid in (5, 6]
    recenter_s: float = 1.5
    ppi: float = 110.0
    min_aoi_mult: float = 2.0  # min AOI side ≥ mult * r


@dataclass
class ReadingConfig:
    """A6 reading behaviour (§11)."""

    font_size: int = 28
    line_spacing: float = 2.0
    para_spacing_lines: float = 1.5
    margin_frac: float = 0.08
    sweep_window_s: float = 0.2
    sweep_amp_frac: float = 0.6  # displacement < -frac * A
    sweep_pre_s: float = 1.0
    sweep_init_amp: float = 0.25  # initial A in iris_rel units
    hmm_step_s: float = 0.2
    p_stay: float = 0.97
    p_next: float = 0.02
    p_back: float = 0.005
    p_skip: float = 0.003
    p_away: float = 0.002
    mind_wander_stale_s: float = 8.0
    mind_wander_away_s: float = 3.0
    blink_rate_mw_mult: float = 1.5
    probe_interval_s: float = 90.0
    calib_max_err_deg: float = 6.0
    recenter_s: float = 1.5


@dataclass
class InteractConfig:
    """A7 gaze interaction (§12)."""

    dwell_s: float = 0.8
    enter_expand: float = 0.10
    leave_expand: float = 0.20
    leave_confirm_s: float = 0.15
    cooldown_s: float = 1.0
    gap_mult: float = 0.5  # min gap between targets ≥ gap_mult * r
    max_grid: int = 3  # at most 3×3
    double_blink_max_gap_s: float = 0.5
    wink_enable: bool = False
    wink_min_s: float = 0.3
    wink_max_s: float = 1.0
    wink_closed_th: float = 0.2
    wink_open_th: float = 0.6
    scroll_bottom_frac: float = 0.20
    scroll_top_frac: float = 0.20
    scroll_down_s: float = 1.0
    scroll_up_s: float = 1.5
    away_pause_s: float = 2.0
    return_resume_s: float = 1.0
    sleep_no_face_s: float = 60.0
    calib_max_err_deg: float = 6.0
    recenter_s: float = 1.5
    free_gaze_s: float = 120.0
    n_selection_trials: int = 12


@dataclass
class LivenessConfig:
    """A8 liveness challenge (§13)."""

    prepare_s: float = 2.0
    follow_s: float = 5.0
    total_s: float = 12.0
    n_blink_prompts_min: int = 1
    n_blink_prompts_max: int = 3
    lissajous_f_min: float = 0.2
    lissajous_f_max: float = 0.4
    follow_corr_th: float = 0.6
    follow_delay_max_s: float = 0.3
    blink_resp_min_s: float = 0.15
    blink_resp_max_s: float = 1.5
    sqi_th: float = 0.5
    hr_min: float = 40.0
    hr_max: float = 150.0
    max_face_loss_s: float = 0.5
    max_retries: int = 1


@dataclass
class RecoveryConfig:
    """A11 post-event return of HR / RMSSD (docs/recovery_design.md)."""

    pre_s: float = 60.0
    horizon_s: float = 180.0
    hold_s: float = 15.0
    step_s: float = 5.0
    min_pre_points: int = 6
    min_coverage: float = 0.6
    hr_cov_min: float = 0.6
    hr_band_bpm: float = 3.0
    rmssd_band_floor: float = 5.0
    max_speech_ratio: float = 0.25
    max_motion_ratio: float = 0.30
    min_points_for_coverage: int = 4


@dataclass
class BreathingCoachConfig:
    """A13 paced breathing (docs/breathing_coach_design.md)."""

    inhale_s: float = 4.0
    exhale_s: float = 6.0
    lock_window_s: float = 60.0
    warmup_s: float = 45.0
    band_half_width_hz: float = 0.02
    spectrum_low_hz: float = 0.04
    spectrum_high_hz: float = 0.40
    resample_hz: float = 4.0
    min_ibi: int = 40
    min_coverage: float = 0.85
    max_speech_ratio: float = 0.25
    max_motion_ratio: float = 0.30
    lock_high: float = 0.35


@dataclass
class SetupConfig:
    """A15 pre-recording gate (docs/setup_coach_design.md)."""

    window_s: float = 8.0
    no_face_frac: float = 0.30
    pose_frac: float = 0.30
    blur_frac: float = 0.40
    motion_frac: float = 0.20
    dark_frac: float = 0.30
    bright_frac: float = 0.30
    glare_frac: float = 0.30
    exposure_jumps: int = 2
    min_ipd_px: float = 40.0
    head_omega_deg_s: float = 20.0
    face_speed_canthal_per_s: float = 0.5
    exposure_jump_gray: float = 15.0
    ready_hold_s: float = 0.8


@dataclass
class FusionConfig:
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    rppg: RppgConfig = field(default_factory=RppgConfig)
    timeline: TimelineConfig = field(default_factory=TimelineConfig)
    gating: GatingConfig = field(default_factory=GatingConfig)
    windows: WindowsConfig = field(default_factory=WindowsConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    fatigue: FatigueConfig = field(default_factory=FatigueConfig)
    health: HealthConfig = field(default_factory=HealthConfig)
    load: LoadConfig = field(default_factory=LoadConfig)
    aoi: AOIConfig = field(default_factory=AOIConfig)
    reading: ReadingConfig = field(default_factory=ReadingConfig)
    interact: InteractConfig = field(default_factory=InteractConfig)
    liveness: LivenessConfig = field(default_factory=LivenessConfig)
    affect: AffectConfig = field(default_factory=AffectConfig)
    physio: PhysioFeaturesConfig = field(default_factory=PhysioFeaturesConfig)
    stress: StressConfig = field(default_factory=StressConfig)
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)
    breathing: BreathingCoachConfig = field(default_factory=BreathingCoachConfig)
    setup: SetupConfig = field(default_factory=SetupConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def _sub(cls, value: Any):
        if not isinstance(value, dict):
            return value
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in value.items() if k in known})

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FusionConfig":
        known = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key not in known:
                continue
            mapping = {
                "capture": CaptureConfig,
                "rppg": RppgConfig,
                "timeline": TimelineConfig,
                "gating": GatingConfig,
                "windows": WindowsConfig,
                "baseline": BaselineConfig,
                "fatigue": FatigueConfig,
                "health": HealthConfig,
                "load": LoadConfig,
                "aoi": AOIConfig,
                "reading": ReadingConfig,
                "interact": InteractConfig,
                "liveness": LivenessConfig,
                "affect": AffectConfig,
                "physio": PhysioFeaturesConfig,
                "stress": StressConfig,
                "recovery": RecoveryConfig,
                "breathing": BreathingCoachConfig,
                "setup": SetupConfig,
            }
            if key in mapping:
                kwargs[key] = cls._sub(mapping[key], value)
            else:
                kwargs[key] = value
        return cls(**kwargs)

    @classmethod
    def _load_file(cls, path: Path | str) -> "FusionConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path


# Attach the class loader after dataclass initialization captures the load field.
# Instances store their own LoadConfig under the same name.
FusionConfig.load = FusionConfig.__dict__["_load_file"]
