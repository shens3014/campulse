"""blendshape → AU proxy mapping (au_proxy_v1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from eye.landmarks import BLENDSHAPE_INDEX, BLENDSHAPE_NAMES

AU_PROXY_VERSION = "au_proxy_v1"

# Order matches design §4.3 / NeutralModel JSON.
AU_NAMES: tuple[str, ...] = (
    "AU1",
    "AU2",
    "AU4",
    "AU5",
    "AU6",
    "AU7",
    "AU9",
    "AU10",
    "AU12",
    "AU14",
    "AU15",
    "AU17",
    "AU20",
    "AU23_24",
    "AU25_26",
    "AU28",
    "AU43",
)

AU_INDEX = {name: i for i, name in enumerate(AU_NAMES)}

# Which facial region each AU belongs to.
AU_REGION: dict[str, str] = {
    "AU1": "upper",
    "AU2": "upper",
    "AU4": "upper",
    "AU5": "eye",  # eye-periocular; blanked during blink
    "AU6": "eye",
    "AU7": "eye",
    "AU9": "lower",
    "AU10": "lower",
    "AU12": "lower",
    "AU14": "lower",
    "AU15": "lower",
    "AU17": "lower",
    "AU20": "lower",
    "AU23_24": "lower",
    "AU25_26": "lower",
    "AU28": "lower",
    "AU43": "eye",
}


def _get(bs: np.ndarray, name: str) -> float:
    idx = BLENDSHAPE_INDEX.get(name)
    if idx is None:
        raise KeyError(f"Unknown blendshape name: {name}")
    if bs.shape[0] <= idx:
        raise ValueError(f"blendshape vector too short for {name}")
    return float(bs[idx])


def _mean(bs: np.ndarray, *names: str) -> float:
    return float(np.mean([_get(bs, n) for n in names]))


@dataclass
class AUProxyResult:
    raw: np.ndarray  # (17,)
    smile_l: float
    smile_r: float
    dimple_l: float
    dimple_r: float


def blendshapes_to_au(bs: np.ndarray | None) -> AUProxyResult | None:
    """Map a (52,) blendshape vector to 17 AU proxies + left/right smile."""
    if bs is None or len(bs) == 0:
        return None
    bs = np.asarray(bs, dtype=float).ravel()
    n = len(BLENDSHAPE_NAMES)
    if bs.shape[0] > n:
        bs = bs[:n]
    elif bs.shape[0] < n:
        bs = np.concatenate([bs, np.zeros(n - bs.shape[0])])
    raw = np.zeros(len(AU_NAMES), dtype=np.float64)
    raw[AU_INDEX["AU1"]] = _get(bs, "browInnerUp")
    raw[AU_INDEX["AU2"]] = _mean(bs, "browOuterUpLeft", "browOuterUpRight")
    raw[AU_INDEX["AU4"]] = _mean(bs, "browDownLeft", "browDownRight")
    raw[AU_INDEX["AU5"]] = _mean(bs, "eyeWideLeft", "eyeWideRight")
    raw[AU_INDEX["AU6"]] = _mean(bs, "cheekSquintLeft", "cheekSquintRight")
    raw[AU_INDEX["AU7"]] = _mean(bs, "eyeSquintLeft", "eyeSquintRight")
    raw[AU_INDEX["AU9"]] = _mean(bs, "noseSneerLeft", "noseSneerRight")
    raw[AU_INDEX["AU10"]] = _mean(bs, "mouthUpperUpLeft", "mouthUpperUpRight")
    smile_l = _get(bs, "mouthSmileLeft")
    smile_r = _get(bs, "mouthSmileRight")
    raw[AU_INDEX["AU12"]] = 0.5 * (smile_l + smile_r)
    dimple_l = _get(bs, "mouthDimpleLeft")
    dimple_r = _get(bs, "mouthDimpleRight")
    raw[AU_INDEX["AU14"]] = 0.5 * (dimple_l + dimple_r)
    raw[AU_INDEX["AU15"]] = _mean(bs, "mouthFrownLeft", "mouthFrownRight")
    raw[AU_INDEX["AU17"]] = _get(bs, "mouthShrugLower")
    raw[AU_INDEX["AU20"]] = _mean(bs, "mouthStretchLeft", "mouthStretchRight")
    raw[AU_INDEX["AU23_24"]] = _mean(bs, "mouthPressLeft", "mouthPressRight")
    raw[AU_INDEX["AU25_26"]] = _get(bs, "jawOpen")
    raw[AU_INDEX["AU28"]] = 0.5 * (_get(bs, "mouthRollLower") + _get(bs, "mouthRollUpper"))
    raw[AU_INDEX["AU43"]] = _mean(bs, "eyeBlinkLeft", "eyeBlinkRight")
    return AUProxyResult(
        raw=raw,
        smile_l=smile_l,
        smile_r=smile_r,
        dimple_l=dimple_l,
        dimple_r=dimple_r,
    )


def smile_asymmetry(smile_l: float, smile_r: float, eps: float = 1e-6) -> float:
    return float((smile_r - smile_l) / (smile_r + smile_l + eps))


def sad_brow_score(act: np.ndarray) -> float:
    """AU1 − 0.5·AU2, gated by AU4 > threshold (caller applies threshold)."""
    return float(
        max(0.0, act[AU_INDEX["AU1"]] - 0.5 * act[AU_INDEX["AU2"]])
    )


def region_mask_for_au(name: str, upper_ok: bool, lower_ok: bool, eye_ok: bool) -> bool:
    region = AU_REGION[name]
    if region == "upper":
        return upper_ok
    if region == "lower":
        return lower_ok
    if region == "eye":
        return eye_ok and upper_ok
    return False
