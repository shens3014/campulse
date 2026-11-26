"""MediaPipe Face Landmarker adapter (sole mediapipe dependency)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from eye.config import EyeConfig
from eye.paths import landmarker_model_path
from eye.types import LandmarkFrame

# Subject-perspective indices (MediaPipe Face Mesh with iris).
# Right / left = subject's right / left.
IRIS_CENTER_R = 468
IRIS_CENTER_L = 473
IRIS_CONTOUR_R = (469, 470, 471, 472)
IRIS_CONTOUR_L = (474, 475, 476, 477)

# EAR six points: p1 outer, p2/p3 upper, p4 inner, p5/p6 lower
EAR_R = (33, 160, 158, 133, 153, 144)
EAR_L = (362, 385, 387, 263, 373, 380)

# Eye corners (outer, inner) for orbital frame
EYE_CORNERS_R = (33, 133)
EYE_CORNERS_L = (362, 263)

# Upper / lower lid midpoints for y normalization
LID_R = (159, 145)  # upper mid-ish, lower mid-ish
LID_L = (386, 374)

# Contour for overlay (subset of eye oval)
EYE_OVAL_R = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
EYE_OVAL_L = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)

# Outer canthi (subject right=33, subject left=263) for distance estimate
OUTER_CANTHUS_R = 33
OUTER_CANTHUS_L = 263

# Mouth aspect ratio: inner lip mid (upper=13, lower=14), inner mouth corners (78, 308)
# Indices verified against MediaPipe Face Mesh topology.
MAR_UPPER = 13
MAR_LOWER = 14
MAR_CORNER_R = 78
MAR_CORNER_L = 308

NOSE_TIP = 1

# MediaPipe Face Landmarker / ARKit 52 blendshape category names (stable by name).
BLENDSHAPE_NAMES: tuple[str, ...] = (
    "_neutral",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
)
BLENDSHAPE_INDEX = {name: i for i, name in enumerate(BLENDSHAPE_NAMES)}

# PnP fallback 3D model points (approximate, mm) and landmark indices
PNP_IDX = {
    "nose": 1,
    "chin": 152,
    "left_eye_outer": 263,  # subject left = image right when front-facing
    "right_eye_outer": 33,
    "mouth_left": 291,
    "mouth_right": 61,
}
PNP_MODEL_3D = np.array(
    [
        [0.0, 0.0, 0.0],  # nose tip
        [0.0, -63.6, -12.5],  # chin
        [-43.3, 32.7, -26.0],  # subject left eye outer
        [43.3, 32.7, -26.0],  # subject right eye outer
        [-28.9, -28.9, -24.1],  # subject left mouth
        [28.9, -28.9, -24.1],  # subject right mouth
    ],
    dtype=np.float64,
)


class FaceLandmarker:
    """Thin wrapper around MediaPipe Tasks FaceLandmarker."""

    def __init__(self, config: EyeConfig | None = None, model_path: Path | str | None = None):
        self.config = config or EyeConfig()
        path = Path(model_path) if model_path else landmarker_model_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"Face landmarker model not found: {path}. "
                "Download face_landmarker.task into models/eye/."
            )
        self._model_path = path
        self._landmarker = None
        self._mode = None
        self._create(video=True)

    def _create(self, video: bool) -> None:
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (
            FaceLandmarker as MPFaceLandmarker,
            FaceLandmarkerOptions,
            RunningMode,
        )

        mode = RunningMode.VIDEO if video else RunningMode.IMAGE
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self._model_path)),
            running_mode=mode,
            num_faces=1,
            min_face_detection_confidence=self.config.min_face_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
            output_facial_transformation_matrixes=True,
            output_face_blendshapes=bool(self.config.output_blendshapes),
        )
        self._landmarker = MPFaceLandmarker.create_from_options(options)
        self._mode = mode
        self._want_blendshapes = bool(self.config.output_blendshapes)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "FaceLandmarker":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def process(self, frame_rgb: np.ndarray, t_ms: int) -> LandmarkFrame:
        """Detect landmarks. frame_rgb is HxWx3 uint8 RGB; t_ms must be monotonic for VIDEO mode."""
        import mediapipe as mp

        h, w = frame_rgb.shape[:2]
        max_side = self.config.landmark_max_side
        scale = 1.0
        infer = frame_rgb
        if max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            infer = cv2.resize(
                frame_rgb,
                (int(round(w * scale)), int(round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(infer))
        result = self._landmarker.detect_for_video(mp_image, int(t_ms))

        empty = LandmarkFrame(
            face_present=False,
            points=np.zeros((0, 3), dtype=np.float64),
            transform=None,
            image_size=(w, h),
            blendshapes=None,
        )
        if not result.face_landmarks:
            return empty

        lm = result.face_landmarks[0]
        ih, iw = infer.shape[:2]
        pts = np.zeros((len(lm), 3), dtype=np.float64)
        inv = 1.0 / scale
        for i, p in enumerate(lm):
            pts[i, 0] = p.x * iw * inv
            pts[i, 1] = p.y * ih * inv
            pts[i, 2] = p.z

        transform = None
        if result.facial_transformation_matrixes:
            transform = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)

        blendshapes = None
        if self._want_blendshapes and result.face_blendshapes:
            blendshapes = _pack_blendshapes(result.face_blendshapes[0])

        return LandmarkFrame(
            face_present=True,
            points=pts,
            transform=transform,
            image_size=(w, h),
            blendshapes=blendshapes,
        )


def _pack_blendshapes(categories) -> np.ndarray:
    """Pack MediaPipe Category list into a fixed (52,) array keyed by name."""
    out = np.zeros(len(BLENDSHAPE_NAMES), dtype=np.float64)
    for cat in categories:
        name = getattr(cat, "category_name", None) or getattr(cat, "name", None)
        if name is None:
            continue
        idx = BLENDSHAPE_INDEX.get(str(name))
        if idx is not None:
            out[idx] = float(cat.score)
    return out


def iris_radius_px(points: np.ndarray, which: str) -> float:
    """Approximate iris radius from contour points."""
    center_idx = IRIS_CENTER_R if which == "R" else IRIS_CENTER_L
    contour = IRIS_CONTOUR_R if which == "R" else IRIS_CONTOUR_L
    c = points[center_idx, :2]
    dists = [float(np.linalg.norm(points[i, :2] - c)) for i in contour]
    return float(np.mean(dists)) if dists else 0.0


def inter_pupillary_distance(points: np.ndarray) -> float:
    if points.shape[0] <= IRIS_CENTER_L:
        return 0.0
    return float(np.linalg.norm(points[IRIS_CENTER_L, :2] - points[IRIS_CENTER_R, :2]))


def canthal_distance_px(points: np.ndarray) -> float | None:
    if points.shape[0] <= max(OUTER_CANTHUS_R, OUTER_CANTHUS_L):
        return None
    d = float(np.linalg.norm(points[OUTER_CANTHUS_L, :2] - points[OUTER_CANTHUS_R, :2]))
    return d if d > 1e-3 else None


def mouth_aspect_ratio(points: np.ndarray) -> float | None:
    need = max(MAR_UPPER, MAR_LOWER, MAR_CORNER_R, MAR_CORNER_L)
    if points.shape[0] <= need:
        return None
    vert = float(np.linalg.norm(points[MAR_UPPER, :2] - points[MAR_LOWER, :2]))
    horiz = float(np.linalg.norm(points[MAR_CORNER_L, :2] - points[MAR_CORNER_R, :2]))
    if horiz < 1e-3:
        return None
    return vert / horiz


def face_center_norm(points: np.ndarray, image_size: tuple[int, int]) -> tuple[float, float] | None:
    if points.shape[0] <= NOSE_TIP:
        return None
    w, h = float(image_size[0]), float(image_size[1])
    if w < 1 or h < 1:
        return None
    x, y = points[NOSE_TIP, :2]
    return float(x / w), float(y / h)
