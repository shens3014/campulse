"""A15 pre-recording picture check. Passing means the last few seconds are usable to start, not that anyone is well."""

from __future__ import annotations

from dataclasses import dataclass, field

from fusion.config import SetupConfig

_PRIORITY = (
    "no_face",
    "face_too_small",
    "pose_extreme",
    "dark",
    "bright",
    "exposure",
    "glare",
    "motion",
    "blur",
)

MESSAGES = {
    "warming": "正在检查画面",
    "no_face": "把脸放进画面中央",
    "face_too_small": "再靠近一些",
    "pose_extreme": "正对摄像头，少歪头",
    "dark": "增加正面光线，避免背光或关灯场景",
    "bright": "避开直射光或过曝，改用侧向柔光",
    "exposure": "避开忽明忽暗或背后强光",
    "glare": "调整角度，减少眼镜或额头高光",
    "motion": "先保持不动",
    "blur": "擦一下镜头，或再对焦",
    "ready": "可以开始",
}


@dataclass
class SetupObservation:
    t: float
    no_face: bool = False
    ipd_px: float | None = None
    pose_extreme: bool = False
    blur: bool = False
    dark: bool = False
    bright: bool = False
    glare: bool = False
    omega_deg_s: float | None = None
    face_speed: float | None = None
    exposure_jump: bool = False


@dataclass
class SetupStatus:
    ready: bool
    primary: str | None
    message: str
    elapsed_s: float
    frame_counts: dict[str, int] = field(default_factory=dict)


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return float(0.5 * (ordered[mid - 1] + ordered[mid]))


def judge(
    observations: list[SetupObservation],
    *,
    elapsed_s: float,
    config: SetupConfig | None = None,
) -> SetupStatus:
    cfg = config or SetupConfig()
    counts = {name: 0 for name in _PRIORITY}
    if elapsed_s < cfg.window_s or not observations:
        return SetupStatus(False, "warming", MESSAGES["warming"], elapsed_s, counts)

    n = len(observations)
    faced = [obs for obs in observations if not obs.no_face]
    counts["no_face"] = sum(1 for obs in observations if obs.no_face)
    ipds = [float(obs.ipd_px) for obs in faced if obs.ipd_px is not None]
    ipd_med = _median(ipds)
    if ipd_med is not None and ipd_med < cfg.min_ipd_px:
        counts["face_too_small"] = len(faced)
    counts["pose_extreme"] = sum(1 for obs in faced if obs.pose_extreme)
    counts["blur"] = sum(1 for obs in observations if obs.blur)
    counts["dark"] = sum(1 for obs in faced if obs.dark)
    counts["bright"] = sum(1 for obs in faced if obs.bright)
    counts["glare"] = sum(1 for obs in faced if obs.glare)
    counts["exposure"] = sum(1 for obs in observations if obs.exposure_jump)

    omegas = [float(obs.omega_deg_s) for obs in observations if obs.omega_deg_s is not None]
    speeds = [float(obs.face_speed) for obs in observations if obs.face_speed is not None]
    omega_med = _median(omegas)
    fast = sum(1 for speed in speeds if speed > cfg.face_speed_canthal_per_s)
    motion = (omega_med is not None and omega_med > cfg.head_omega_deg_s) or (
        speeds and fast / len(speeds) > cfg.motion_frac
    )
    if motion:
        counts["motion"] = n

    failed: list[str] = []
    if counts["no_face"] / n > cfg.no_face_frac:
        failed.append("no_face")
    if counts["face_too_small"]:
        failed.append("face_too_small")
    if faced and counts["pose_extreme"] / len(faced) > cfg.pose_frac:
        failed.append("pose_extreme")
    if faced and counts["dark"] / len(faced) > cfg.dark_frac:
        failed.append("dark")
    if faced and counts["bright"] / len(faced) > cfg.bright_frac:
        failed.append("bright")
    if counts["exposure"] >= cfg.exposure_jumps:
        failed.append("exposure")
    if faced and counts["glare"] / len(faced) > cfg.glare_frac:
        failed.append("glare")
    if motion:
        failed.append("motion")
    if counts["blur"] / n > cfg.blur_frac:
        failed.append("blur")

    if not failed:
        return SetupStatus(True, None, MESSAGES["ready"], elapsed_s, counts)
    primary = min(failed, key=lambda name: _PRIORITY.index(name))
    return SetupStatus(False, primary, MESSAGES[primary], elapsed_s, counts)


class SetupCheck:
    def __init__(self, config: SetupConfig | None = None):
        self.cfg = config or SetupConfig()
        self._obs: list[SetupObservation] = []
        self._t0: float | None = None

    def update(self, obs: SetupObservation) -> SetupStatus:
        if self._t0 is None:
            self._t0 = obs.t
        self._obs.append(obs)
        elapsed = obs.t - self._t0
        if elapsed >= self.cfg.window_s:
            self._obs = [item for item in self._obs if obs.t - item.t <= self.cfg.window_s + 1e-6]
            window = self._obs
        else:
            window = self._obs
        return judge(window, elapsed_s=elapsed, config=self.cfg)
