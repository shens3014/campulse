"""Centralized eye-pipeline parameters."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass
class EyeConfig:
    # Landmarks / preprocess
    landmark_max_side: int = 960
    min_face_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    min_ipd_px_blink: float = 40.0
    min_ipd_px_pupil: float = 60.0

    # One Euro Filter
    one_euro_min_cutoff: float = 1.0
    one_euro_beta: float = 0.01
    one_euro_d_cutoff: float = 1.0

    # Head pose
    pose_yaw_hard_deg: float = 30.0
    pose_pitch_hard_deg: float = 25.0
    pnp_reproj_err_px: float = 10.0

    # Quality
    quality_valid_min: float = 0.5
    face_gray_dark: float = 50.0
    face_gray_bright: float = 210.0
    glare_gray: float = 245.0
    glare_frac: float = 0.05
    blur_baseline_frac: float = 0.40
    invalid_gap_reset_s: float = 2.0

    # Blink
    close_th: float = 0.35
    open_th: float = 0.55
    min_blink_s: float = 0.05
    max_blink_s: float = 0.50
    perclos_window_s: float = 60.0
    rate_window_s: float = 60.0
    ear_open_window_s: float = 30.0
    ear_open_percentile: float = 90.0
    ear_min_percentile: float = 5.0
    closing_confirm_frames: int = 2
    blink_drop_speed_min: float = 1.5  # openness units / s for "fast" drop
    pitch_iris_calib_window_s: float = 30.0
    partial_blink_th: float = 0.25
    intentional_blink_min_s: float = 0.6
    intentional_blink_max_s: float = 1.5

    # Gaze direction
    gaze_center_th: float = 0.25
    gaze_hysteresis: float = 0.05
    gaze_yaw_comp: float = 0.008  # a_x: iris_rel per degree yaw
    gaze_pitch_comp: float = 0.008
    direction_vote_window_s: float = 0.20

    # Calibration / screen mapping
    calib_margin: float = 0.10
    calib_point_display_s: float = 2.0
    calib_settle_s: float = 0.6
    calib_min_frames_per_point: int = 15
    calib_alphas: tuple[float, ...] = (0.1, 1.0, 10.0)
    calib_accept_err_deg: float = 5.0
    default_distance_cm: float = 55.0
    pose_drift_std_mult: float = 2.0
    pose_drift_hold_s: float = 5.0
    # F0 calibration improvements (§5.4 C1–C5)
    calib_grid_n: int = 3  # C4: default 3×3 = 9-point train grid (validation still 4 points)
    calib_head_std_deg: float = 1.5  # C1: yaw/pitch std threshold
    calib_outlier_mad: float = 3.0  # C2: per-point MAD outlier reject
    calib_point_retry_err_deg: float = 8.0  # C5: remasure single val point above this
    adult_canthal_cm: float = 9.0  # §5.3 uncalibrated distance prior
    recenter_display_s: float = 1.5

    # Pupil (experimental)
    pupil_roi_scale: float = 1.2
    pupil_roi_size: int = 64
    pupil_area_min_frac: float = 0.05
    pupil_area_max_frac: float = 0.60
    pupil_axis_ratio_max: float = 1.5
    pupil_median_window_s: float = 0.5

    # Events / I-VT (experimental)
    fixation_vel_deg_s: float = 30.0
    saccade_vel_deg_s: float = 100.0
    min_fixation_s: float = 0.10
    merge_fixation_gap_s: float = 0.075
    merge_fixation_gap_deg: float = 1.0
    iris_rel_saccade_speed: float = 2.0  # units / s when uncalibrated

    # Runtime
    warmup_s: float = 5.0
    experimental: bool = False
    # Affect / blendshapes (A9). Default off so eye-only runs stay unchanged.
    output_blendshapes: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["calib_alphas"] = list(self.calib_alphas)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EyeConfig":
        known = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key not in known:
                continue
            if key == "calib_alphas":
                kwargs[key] = tuple(value)
            else:
                kwargs[key] = value
        return cls(**kwargs)

    @classmethod
    def load(cls, path: Path | str) -> "EyeConfig":
        path = Path(path)
        return cls.from_dict(json.loads(path.read_text()))

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path
