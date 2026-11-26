"""Head pose from MediaPipe transform matrix, with PnP fallback."""

from __future__ import annotations

import math

import cv2
import numpy as np

from eye.config import EyeConfig
from eye.landmarks import PNP_IDX, PNP_MODEL_3D
from eye.types import HeadPose, LandmarkFrame


def _rotation_matrix_to_euler(R: np.ndarray) -> tuple[float, float, float]:
    """Return yaw (Y), pitch (X), roll (Z) in degrees.

    Convention: yaw right-positive, pitch up-positive (subject/camera facing).
    MediaPipe facial transform maps model → camera; we extract R from the 4x4.
    """
    # Clamp for numerical safety
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
        roll = math.atan2(R[2, 1], R[2, 2])
    else:
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(-R[0, 1], R[1, 1])
        roll = 0.0
    # MediaPipe: +pitch often nods down in camera coords; flip to "look up = +"
    return math.degrees(yaw), -math.degrees(pitch), math.degrees(roll)


def pose_from_transform(transform: np.ndarray) -> HeadPose | None:
    if transform is None or transform.shape != (4, 4):
        return None
    R = transform[:3, :3]
    if not np.isfinite(R).all():
        return None
    yaw, pitch, roll = _rotation_matrix_to_euler(R)
    return HeadPose(yaw=yaw, pitch=pitch, roll=roll, source="mediapipe", ok=True)


def pose_from_pnp(lm: LandmarkFrame, config: EyeConfig) -> HeadPose | None:
    if not lm.face_present or lm.points.shape[0] < 300:
        return None
    w, h = lm.image_size
    image_pts = np.array(
        [
            lm.points[PNP_IDX["nose"], :2],
            lm.points[PNP_IDX["chin"], :2],
            lm.points[PNP_IDX["left_eye_outer"], :2],
            lm.points[PNP_IDX["right_eye_outer"], :2],
            lm.points[PNP_IDX["mouth_left"], :2],
            lm.points[PNP_IDX["mouth_right"], :2],
        ],
        dtype=np.float64,
    )
    if not np.isfinite(image_pts).all():
        return None

    focal = float(w)
    cam = np.array(
        [[focal, 0, w / 2.0], [0, focal, h / 2.0], [0, 0, 1]],
        dtype=np.float64,
    )
    dist = np.zeros(4)
    ok, rvec, tvec = cv2.solvePnP(
        PNP_MODEL_3D,
        image_pts,
        cam,
        dist,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None
    proj, _ = cv2.projectPoints(PNP_MODEL_3D, rvec, tvec, cam, dist)
    err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - image_pts, axis=1)))
    if err > config.pnp_reproj_err_px:
        return None
    R, _ = cv2.Rodrigues(rvec)
    yaw, pitch, roll = _rotation_matrix_to_euler(R)
    return HeadPose(yaw=yaw, pitch=pitch, roll=roll, source="pnp", ok=True)


def estimate_head_pose(lm: LandmarkFrame, config: EyeConfig | None = None) -> HeadPose:
    config = config or EyeConfig()
    if lm.face_present and lm.transform is not None:
        pose = pose_from_transform(lm.transform)
        if pose is not None:
            return pose
    pose = pose_from_pnp(lm, config)
    if pose is not None:
        return pose
    return HeadPose(yaw=0.0, pitch=0.0, roll=0.0, source="mediapipe", ok=False)
