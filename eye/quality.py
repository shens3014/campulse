"""Frame-level quality gate."""

from __future__ import annotations

import numpy as np

from eye.config import EyeConfig
from eye.landmarks import (
    EAR_L,
    EAR_R,
    IRIS_CENTER_L,
    IRIS_CENTER_R,
    inter_pupillary_distance,
)
from eye.types import HeadPose, LandmarkFrame, QualityState


def _clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def _eye_roi(frame_rgb: np.ndarray, points: np.ndarray, indices: tuple[int, ...], pad: float = 0.3):
    h, w = frame_rgb.shape[:2]
    pts = points[list(indices), :2]
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    bw, bh = x1 - x0, y1 - y0
    x0 = int(max(0, x0 - pad * bw))
    y0 = int(max(0, y0 - pad * bh))
    x1 = int(min(w, x1 + pad * bw))
    y1 = int(min(h, y1 + pad * bh))
    if x1 <= x0 or y1 <= y0:
        return None
    return frame_rgb[y0:y1, x0:x1]


class QualityGate:
    def __init__(self, config: EyeConfig | None = None):
        self.config = config or EyeConfig()
        self._blur_baseline: float | None = None

    def reset(self) -> None:
        self._blur_baseline = None

    def evaluate(
        self,
        frame_rgb: np.ndarray,
        lm: LandmarkFrame,
        pose: HeadPose,
    ) -> QualityState:
        cfg = self.config
        reasons: list[str] = []
        hard = False

        if not lm.face_present or lm.points.shape[0] == 0:
            return QualityState(score=0.0, valid=False, reasons=["no_face"])

        # Hard: extreme pose
        pose_pen = 0.0
        if pose.ok:
            yaw_r = abs(pose.yaw) / cfg.pose_yaw_hard_deg
            pitch_r = abs(pose.pitch) / cfg.pose_pitch_hard_deg
            if yaw_r > 1.0 or pitch_r > 1.0:
                reasons.append("pose_extreme")
                hard = True
            pose_pen = _clip01(max(yaw_r, pitch_r))
        else:
            reasons.append("pose_bad")
            pose_pen = 1.0

        ipd = inter_pupillary_distance(lm.points)
        size_pen = 0.0
        if ipd < cfg.min_ipd_px_blink:
            reasons.append("face_too_small")
            hard = True
            size_pen = 1.0
        else:
            # Soft: ideal around 80+ px; linear toward hard threshold
            ideal = 80.0
            if ipd < ideal:
                size_pen = _clip01((ideal - ipd) / (ideal - cfg.min_ipd_px_blink))

        # Face ROI luminance
        gray = None
        light_pen = 0.0
        face_roi_luma: float | None = None
        face_pts = lm.points[:, :2]
        x0, y0 = face_pts.min(axis=0).astype(int)
        x1, y1 = face_pts.max(axis=0).astype(int)
        h, w = frame_rgb.shape[:2]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 > x0 and y1 > y0:
            face_roi = frame_rgb[y0:y1, x0:x1]
            gray = (
                0.299 * face_roi[:, :, 0]
                + 0.587 * face_roi[:, :, 1]
                + 0.114 * face_roi[:, :, 2]
            )
            mean_g = float(np.mean(gray))
            face_roi_luma = mean_g
            if mean_g < cfg.face_gray_dark:
                reasons.append("dark")
                light_pen = _clip01((cfg.face_gray_dark - mean_g) / cfg.face_gray_dark)
            elif mean_g > cfg.face_gray_bright:
                reasons.append("bright")
                light_pen = _clip01((mean_g - cfg.face_gray_bright) / (255.0 - cfg.face_gray_bright))

        # Glare in eye ROIs
        glare_pen = 0.0
        eye_indices = EAR_R + EAR_L + (IRIS_CENTER_R, IRIS_CENTER_L)
        eye_roi = _eye_roi(frame_rgb, lm.points, eye_indices, pad=0.5)
        blur_pen = 0.0
        if eye_roi is not None and eye_roi.size > 0:
            eye_gray = (
                0.299 * eye_roi[:, :, 0]
                + 0.587 * eye_roi[:, :, 1]
                + 0.114 * eye_roi[:, :, 2]
            )
            frac = float(np.mean(eye_gray > cfg.glare_gray))
            if frac > cfg.glare_frac:
                reasons.append("glare")
                glare_pen = _clip01(frac / max(cfg.glare_frac * 3, 1e-6))

            # Laplacian variance for blur
            import cv2

            lap = cv2.Laplacian(eye_gray.astype(np.float32), cv2.CV_32F)
            var = float(lap.var())
            if self._blur_baseline is None and var > 1.0:
                self._blur_baseline = var
            elif self._blur_baseline is not None:
                # Slowly raise baseline with sharp frames
                if var > self._blur_baseline:
                    self._blur_baseline = 0.95 * self._blur_baseline + 0.05 * var
                thr = self._blur_baseline * cfg.blur_baseline_frac
                if var < thr:
                    reasons.append("blur")
                    blur_pen = _clip01(1.0 - var / max(thr, 1e-6))

        score = 1.0 - (
            0.35 * pose_pen
            + 0.25 * size_pen
            + 0.20 * light_pen
            + 0.10 * glare_pen
            + 0.10 * blur_pen
        )
        score = _clip01(score)
        valid = (not hard) and score >= cfg.quality_valid_min
        return QualityState(
            score=score, valid=valid, reasons=reasons, face_roi_luma=face_roi_luma
        )
