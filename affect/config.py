"""Centralized affect-pipeline parameters (A9)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass
class AffectConfig:
    # Quality / region gates
    pose_yaw_hard_deg: float = 20.0
    pose_pitch_hard_deg: float = 20.0
    min_ipd_px: float = 60.0
    mar_std_th: float = 0.05
    mar_window_s: float = 1.0
    speech_pre_s: float = 0.0
    speech_post_s: float = 0.20
    blink_eye_pre_s: float = 0.10
    blink_eye_post_s: float = 0.10
    yawn_mar_th: float = 0.6
    yawn_min_s: float = 1.5
    occlusion_jump: float = 0.6
    region_gap_hold_s: float = 0.30

    # Neutral / pose correction
    neutral_fit_s: float = 60.0
    online_update_beta: float = 0.01
    online_update_every_s: float = 5.0
    online_update_max_delta: float = 0.10
    default_full_scale_delta: float = 0.5
    pose_ridge_alpha: float = 1.0
    epsilon: float = 1e-6

    # Display smoothing (events use raw)
    one_euro_min_cutoff: float = 1.5
    one_euro_beta: float = 0.05
    one_euro_d_cutoff: float = 1.0

    # Event thresholds (on / off hysteresis)
    smile_on: float = 0.35
    smile_off: float = 0.20
    smile_min_s: float = 0.30
    smile_max_s: float = 30.0
    duchenne_on: float = 0.30
    duchenne_off: float = 0.18
    duchenne_au6_frac: float = 0.60
    frown_on: float = 0.40
    frown_off: float = 0.25
    frown_min_s: float = 0.50
    frown_max_s: float = 60.0
    brow_raise_on: float = 0.40
    brow_raise_off: float = 0.25
    brow_raise_min_s: float = 0.20
    brow_raise_max_s: float = 5.0
    sad_brow_on: float = 0.30
    sad_brow_off: float = 0.18
    sad_brow_min_s: float = 0.50
    sad_brow_max_s: float = 60.0
    sad_brow_au4_min: float = 0.15
    lip_press_on: float = 0.40
    lip_press_off: float = 0.25
    lip_press_min_s: float = 0.50
    lip_press_max_s: float = 30.0
    nose_wrinkle_on: float = 0.35
    nose_wrinkle_off: float = 0.20
    nose_wrinkle_min_s: float = 0.20
    nose_wrinkle_max_s: float = 5.0
    speech_overlap_low_conf: float = 0.50

    # Frame valence weights (provisional)
    w_au12: float = 1.0
    w_duchenne: float = 0.5
    w_au4: float = 1.0
    w_au15: float = 1.0
    w_sad_brow: float = 1.0
    w_disgust: float = 0.7
    w_au20: float = 0.5
    w_lip_press: float = 0.3

    # Prototype display
    proto_min_score: float = 0.30
    contempt_asym_th: float = 0.40

    # Optional classifier
    classifier_enabled: bool = False
    classifier_hz: float = 5.0
    classifier_hold_s: float = 0.40
    classifier_threads: int = 1
    classifier_input_size: int = 224

    # State layer (also mirrored in FusionConfig.affect)
    valence_thr: float = 0.5
    arousal_thr: float = 0.5
    label_hold_steps: int = 2
    display_tau_s: float = 15.0
    speech_ratio_partial: float = 0.5
    speech_ratio_block: float = 0.8
    conf_min_show: float = 0.3
    sam_interval_s: float = 900.0
    sam_timeout_s: float = 10.0
    frown_offscreen_th: float = 0.2
    frown_neg_au_th: float = 0.2
    engagement_effort_th: float = 0.5

    # Valence rule weights (provisional §7.2)
    weight_expr_valence: float = 0.40
    weight_smile_ratio: float = 0.20
    weight_duchenne_ratio: float = 0.10
    weight_frown_neg: float = 0.10
    weight_sad_brow: float = 0.10
    weight_nose_wrinkle: float = 0.05
    weight_lip_press: float = 0.05

    # Arousal weights (shared with arousal_physio)
    weight_hr_gated: float = 0.30
    weight_rmssd: float = 0.25
    weight_facial_activity: float = 0.15
    weight_head_speed_arousal: float = 0.10
    weight_blink_rate_arousal: float = 0.10
    weight_pupil_resid: float = 0.0  # experimental; enable via --experimental

    # Personal model
    ridge_alpha: float = 1.0
    min_sam_labels: int = 150
    min_protocol_sessions: int = 8
    min_spearman: float = 0.4
    fallback_disagree_sessions: int = 3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AffectConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def load(cls, path: Path | str) -> "AffectConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path
