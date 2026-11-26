"""Optional ONNX facial expression classifier (§4.9 / E5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from eye.types import LandmarkFrame

# Common AffectNet / HSEmotion-style 8-class order (may be remapped via meta).
DEFAULT_LABELS = (
    "Neutral",
    "Happiness",
    "Sadness",
    "Surprise",
    "Fear",
    "Disgust",
    "Anger",
    "Contempt",
)

# Landmark indices for alignment (subject perspective).
_LEFT_EYE = 263  # subject left outer
_RIGHT_EYE = 33
_MOUTH = 13


class ExpressionClassifier:
    """Lightweight ONNX wrapper. Disabled unless a model path is provided."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        input_size: int = 224,
        threads: int = 1,
        labels: tuple[str, ...] | None = None,
        input_name: str | None = None,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Affect classifier not found: {self.model_path}")
        self.input_size = int(input_size)
        self.labels = labels or DEFAULT_LABELS
        self._session = None
        self._input_name = input_name
        self._threads = int(threads)
        self._init_session()

    def _init_session(self) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self._threads
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        if self._input_name is None:
            self._input_name = self._session.get_inputs()[0].name

    def predict(self, frame_rgb: np.ndarray, lm: LandmarkFrame) -> dict[str, Any] | None:
        if self._session is None or not lm.face_present or lm.points.shape[0] < 300:
            return None
        crop = _align_face_crop(frame_rgb, lm.points, self.input_size)
        if crop is None:
            return None
        # NCHW float32 [0,1]
        x = crop.astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None, ...]
        outputs = self._session.run(None, {self._input_name: x})
        return _parse_outputs(outputs, self.labels)


def _align_face_crop(
    frame_rgb: np.ndarray, points: np.ndarray, size: int
) -> np.ndarray | None:
    import cv2

    try:
        le = points[_LEFT_EYE, :2]
        re = points[_RIGHT_EYE, :2]
        mouth = points[_MOUTH, :2]
    except Exception:
        return None
    eye_c = 0.5 * (le + re)
    # Similarity: map eye midline horizontal, scale by IPD
    ipd = float(np.linalg.norm(le - re))
    if ipd < 10:
        return None
    angle = float(np.degrees(np.arctan2(le[1] - re[1], le[0] - re[0])))
    # Desired: eyes at 0.35*size height, IPD ≈ 0.35*size
    scale = (0.35 * size) / ipd
    M = cv2.getRotationMatrix2D((float(eye_c[0]), float(eye_c[1])), angle, scale)
    # Translate so eye center → (size/2, 0.35*size)
    M[0, 2] += size / 2.0 - eye_c[0]
    M[1, 2] += 0.35 * size - eye_c[1]
    # Small mouth vertical prior unused beyond scale
    _ = mouth
    out = cv2.warpAffine(
        frame_rgb,
        M,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return out


def _parse_outputs(outputs: list, labels: tuple[str, ...]) -> dict[str, Any]:
    """Best-effort parse: first output logits/probs; optional valence/arousal heads."""
    result: dict[str, Any] = {}
    arr0 = np.asarray(outputs[0]).ravel()
    if arr0.size >= len(labels):
        logits = arr0[: len(labels)]
        # softmax
        e = np.exp(logits - np.max(logits))
        probs = e / max(float(np.sum(e)), 1e-9)
        result["probs"] = {labels[i]: float(probs[i]) for i in range(len(labels))}
        top_i = int(np.argmax(probs))
        result["top"] = labels[top_i]
        result["top_score"] = float(probs[top_i])
        # Heuristic valence/arousal from class probs if no dedicated heads
        pos = float(probs[labels.index("Happiness")]) if "Happiness" in labels else 0.0
        neg = 0.0
        for name in ("Sadness", "Fear", "Disgust", "Anger", "Contempt"):
            if name in labels:
                neg += float(probs[labels.index(name)])
        result["valence"] = float(np.clip(pos - neg, -1, 1))
        act = 0.0
        for name in ("Surprise", "Fear", "Anger", "Happiness"):
            if name in labels:
                act += float(probs[labels.index(name)])
        calm = float(probs[labels.index("Neutral")]) if "Neutral" in labels else 0.0
        if "Sadness" in labels:
            calm += 0.5 * float(probs[labels.index("Sadness")])
        result["arousal"] = float(np.clip(act - calm, -1, 1))
    # Dedicated VA heads if present
    if len(outputs) >= 2:
        va = np.asarray(outputs[1]).ravel()
        if va.size >= 2:
            result["valence"] = float(va[0])
            result["arousal"] = float(va[1])
    return result
