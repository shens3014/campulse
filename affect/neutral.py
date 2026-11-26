"""Personal neutral face + head-pose correction (§4.4–4.5)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from affect.au_map import AU_NAMES, AU_PROXY_VERSION
from affect.config import AffectConfig


class NeutralModel:
    """Pose-correct then normalize AU proxies to personal activation [0, 1]."""

    def __init__(
        self,
        subject_id: str = "self",
        config: AffectConfig | None = None,
        *,
        n_au: int | None = None,
    ):
        self.config = config or AffectConfig()
        self.subject_id = subject_id
        self.n_au = int(n_au or len(AU_NAMES))
        self.neutral = np.zeros(self.n_au, dtype=float)
        self.full_scale = np.full(self.n_au, self.config.default_full_scale_delta, dtype=float)
        # pose_coef[k] = [b_yaw, b_pitch, b_|yaw|]
        self.pose_coef = np.zeros((self.n_au, 3), dtype=float)
        self.unreliable: set[str] = set()
        self.pose_ref: dict[str, float] = {"yaw_mean": 0.0, "pitch_mean": 0.0}
        self.posed_rank_pass: dict[str, int] = {}
        self.calibrated = False
        self.trained_at: str | None = None
        self.mediapipe_version: str | None = None
        self.landmarker_sha256: str | None = None

        # Online fitting state
        self._pose_samples_x: list[np.ndarray] = []
        self._pose_samples_y: list[np.ndarray] = []
        self._neutral_hist: list[np.ndarray] = []
        self._session_t0: float | None = None
        self._last_online_t: float | None = None
        self._fitted_pose = False

    def start_session(self, t0: float = 0.0) -> None:
        self._session_t0 = float(t0)
        self._pose_samples_x.clear()
        self._pose_samples_y.clear()
        self._neutral_hist.clear()
        self._last_online_t = None
        if not self.calibrated:
            self._fitted_pose = False

    def correct_pose(self, au_raw: np.ndarray, yaw: float, pitch: float) -> np.ndarray:
        x = np.asarray(au_raw, dtype=float).ravel()
        yaw = float(yaw)
        pitch = float(pitch)
        design = np.array([yaw, pitch, abs(yaw)], dtype=float)
        return x - self.pose_coef @ design

    def activation(
        self, au_raw: np.ndarray, yaw: float, pitch: float
    ) -> np.ndarray:
        cfg = self.config
        hat = self.correct_pose(au_raw, yaw, pitch)
        n = self.neutral
        m = n + np.maximum(self.full_scale, cfg.epsilon)
        act = (hat - n) / (m - n + cfg.epsilon)
        return np.clip(act, 0.0, 1.0)

    def observe_for_fit(
        self,
        au_raw: np.ndarray,
        yaw: float,
        pitch: float,
        t: float,
        *,
        low_expression: bool,
    ) -> None:
        """Accumulate samples for online pose + neutral fitting (uncalibrated)."""
        if self.calibrated and self._fitted_pose:
            return
        if self._session_t0 is None:
            self._session_t0 = t
        if t - self._session_t0 > self.config.neutral_fit_s:
            if not self._fitted_pose and len(self._pose_samples_x) >= 30:
                self._fit_pose_online()
            return
        if not low_expression:
            return
        x = np.asarray(au_raw, dtype=float).ravel()
        self._pose_samples_x.append(np.array([yaw, pitch, abs(yaw)], dtype=float))
        self._pose_samples_y.append(x.copy())
        self._neutral_hist.append(x.copy())

    def _fit_pose_online(self) -> None:
        if len(self._pose_samples_x) < 10:
            return
        X = np.asarray(self._pose_samples_x, dtype=float)
        Y = np.asarray(self._pose_samples_y, dtype=float)
        alpha = self.config.pose_ridge_alpha
        xtx = X.T @ X + alpha * np.eye(3)
        for k in range(self.n_au):
            xty = X.T @ Y[:, k]
            try:
                self.pose_coef[k] = np.linalg.solve(xtx, xty)
            except np.linalg.LinAlgError:
                self.pose_coef[k] = 0.0
        # Neutral = 20th percentile of pose-corrected residuals during fit window
        corrected = []
        for x, y in zip(X, Y):
            corrected.append(y - self.pose_coef @ x)
        arr = np.asarray(corrected, dtype=float)
        self.neutral = np.percentile(arr, 20, axis=0)
        self.full_scale = np.maximum(
            self.config.default_full_scale_delta,
            np.percentile(arr, 95, axis=0) - self.neutral,
        )
        self._fitted_pose = True

    def update_online(
        self,
        au_raw: np.ndarray,
        yaw: float,
        pitch: float,
        t: float,
        *,
        face_calm: bool,
    ) -> None:
        """Slow drift tracking of neutral on calm frames (§4.5)."""
        if not face_calm:
            return
        if self._last_online_t is not None and (
            t - self._last_online_t < self.config.online_update_every_s
        ):
            return
        hat = self.correct_pose(au_raw, yaw, pitch)
        self._neutral_hist.append(hat.copy())
        # Keep ~300 s worth at 5 s steps ≈ 60 samples; store more raw frames
        if len(self._neutral_hist) > 9000:
            self._neutral_hist = self._neutral_hist[-9000:]
        if len(self._neutral_hist) < 30:
            return
        arr = np.asarray(self._neutral_hist[-900:], dtype=float)  # ~30 s @ 30 fps
        q20 = np.percentile(arr, 20, axis=0)
        beta = self.config.online_update_beta
        new_n = (1.0 - beta) * self.neutral + beta * q20
        # Clamp drift relative to calibrated (or current) neutral
        max_d = self.config.online_update_max_delta
        delta = np.clip(new_n - self.neutral, -max_d, max_d)
        # Also keep absolute distance from calibrated anchor if available
        if self.calibrated:
            anchor = self.neutral  # already current; use full_scale as soft bound
            new_n = self.neutral + delta
            new_n = np.clip(new_n, anchor - max_d, anchor + max_d)
        else:
            new_n = self.neutral + delta
        self.neutral = new_n
        self._last_online_t = t

    def fit_from_calibration(
        self,
        samples: list[dict[str, Any]],
        *,
        mediapipe_version: str | None = None,
        landmarker_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Fit from affect_calibrate.py samples.

        Each sample: {step, au_raw (17,), yaw, pitch}
        Steps: neutral, pose, posed_<AU>, neutral_retest
        """
        neutrals = [s for s in samples if s.get("step") in ("neutral", "neutral_retest")]
        poses = [s for s in samples if s.get("step") == "pose"]
        if len(neutrals) < 10:
            raise ValueError("Need ≥10 neutral frames for calibration")

        # Pose regression on pose + neutral (low expression) frames
        pose_pool = poses + neutrals
        if len(pose_pool) >= 20:
            X = np.asarray(
                [[s["yaw"], s["pitch"], abs(float(s["yaw"]))] for s in pose_pool],
                dtype=float,
            )
            Y = np.asarray([s["au_raw"] for s in pose_pool], dtype=float)
            alpha = self.config.pose_ridge_alpha
            xtx = X.T @ X + alpha * np.eye(3)
            for k in range(self.n_au):
                try:
                    self.pose_coef[k] = np.linalg.solve(xtx, X.T @ Y[:, k])
                except np.linalg.LinAlgError:
                    self.pose_coef[k] = 0.0

        def _corrected(s):
            return self.correct_pose(s["au_raw"], s["yaw"], s["pitch"])

        neu_arr = np.asarray([_corrected(s) for s in neutrals], dtype=float)
        self.neutral = np.median(neu_arr, axis=0)

        # Full scale from posed peaks
        full = np.full(self.n_au, self.config.default_full_scale_delta, dtype=float)
        rank_pass: dict[str, int] = {}
        for au_name in AU_NAMES:
            posed = [s for s in samples if s.get("step") == f"posed_{au_name}"]
            if not posed:
                continue
            corr = np.asarray([_corrected(s) for s in posed], dtype=float)
            k = AU_NAMES.index(au_name)
            peak = float(np.percentile(corr[:, k], 95))
            full[k] = max(self.config.default_full_scale_delta, peak - self.neutral[k])
            # Rank check: expected AU among top-2 mean activations in that step
            means = corr.mean(axis=0)
            order = np.argsort(-means)
            top2 = {AU_NAMES[i] for i in order[:2]}
            rank_pass[au_name] = 1 if au_name in top2 else 0

        # Per-round rank if round field present
        by_round: dict[tuple[str, int], list] = {}
        for s in samples:
            step = s.get("step", "")
            if not step.startswith("posed_"):
                continue
            au_name = step[len("posed_") :]
            key = (au_name, int(s.get("round", 0)))
            by_round.setdefault(key, []).append(s)
        if by_round:
            rank_pass = {}
            for (au_name, _rnd), group in by_round.items():
                corr = np.asarray([_corrected(s) for s in group], dtype=float)
                means = corr.mean(axis=0)
                order = np.argsort(-means)
                top2 = {AU_NAMES[i] for i in order[:2]}
                rank_pass[au_name] = rank_pass.get(au_name, 0) + (1 if au_name in top2 else 0)
            for au_name in list(rank_pass.keys()):
                # also update full scale from all posed frames of that AU
                posed = [s for s in samples if s.get("step") == f"posed_{au_name}"]
                if posed:
                    corr = np.asarray([_corrected(s) for s in posed], dtype=float)
                    k = AU_NAMES.index(au_name)
                    peak = float(np.percentile(corr[:, k], 95))
                    full[k] = max(
                        self.config.default_full_scale_delta, peak - self.neutral[k]
                    )

        self.full_scale = full
        self.posed_rank_pass = rank_pass
        self.unreliable = {
            au for au, n in rank_pass.items() if n < 1 and au in AU_NAMES
        }
        # Retest check
        retest = [s for s in samples if s.get("step") == "neutral_retest"]
        first = [s for s in samples if s.get("step") == "neutral"]
        retest_ok = True
        if retest and first:
            a = np.median([_corrected(s) for s in first], axis=0)
            b = np.median([_corrected(s) for s in retest], axis=0)
            if np.max(np.abs(a - b)) >= 0.08:
                retest_ok = False

        yaw_vals = [float(s["yaw"]) for s in neutrals]
        pitch_vals = [float(s["pitch"]) for s in neutrals]
        self.pose_ref = {
            "yaw_mean": float(np.mean(yaw_vals)),
            "pitch_mean": float(np.mean(pitch_vals)),
        }
        self.calibrated = True
        self._fitted_pose = True
        self.trained_at = datetime.now(timezone.utc).isoformat()
        self.mediapipe_version = mediapipe_version
        self.landmarker_sha256 = landmarker_sha256
        n_pass = sum(1 for au, n in rank_pass.items() if n >= 1)
        return {
            "n_actions_pass": n_pass,
            "n_actions": len(rank_pass),
            "unreliable": sorted(self.unreliable),
            "retest_ok": retest_ok,
            "rank_pass": dict(rank_pass),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "affect_neutral_v1",
            "subject_id": self.subject_id,
            "au_proxy": AU_PROXY_VERSION,
            "au_names": list(AU_NAMES),
            "neutral": self.neutral.tolist(),
            "full_scale": self.full_scale.tolist(),
            "pose_coef": self.pose_coef.tolist(),
            "unreliable": sorted(self.unreliable),
            "posed_rank_pass": self.posed_rank_pass,
            "pose_ref": self.pose_ref,
            "calibrated": self.calibrated,
            "mediapipe_version": self.mediapipe_version,
            "landmarker_sha256": self.landmarker_sha256,
            "trained_at": self.trained_at,
        }

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(
        cls, path: Path | str, config: AffectConfig | None = None
    ) -> "NeutralModel":
        path = Path(path)
        data = json.loads(path.read_text())
        obj = cls(data.get("subject_id", "self"), config)
        obj.neutral = np.asarray(data["neutral"], dtype=float)
        obj.full_scale = np.asarray(data["full_scale"], dtype=float)
        obj.pose_coef = np.asarray(data["pose_coef"], dtype=float)
        obj.unreliable = set(data.get("unreliable") or [])
        obj.posed_rank_pass = dict(data.get("posed_rank_pass") or {})
        obj.pose_ref = dict(data.get("pose_ref") or obj.pose_ref)
        obj.calibrated = bool(data.get("calibrated", True))
        obj.trained_at = data.get("trained_at")
        obj.mediapipe_version = data.get("mediapipe_version")
        obj.landmarker_sha256 = data.get("landmarker_sha256")
        obj._fitted_pose = True
        return obj

    def drift_alert(self, yaw: float, pitch: float) -> bool:
        if not self.calibrated:
            return False
        return (
            abs(yaw - self.pose_ref.get("yaw_mean", 0.0)) > 12.0
            or abs(pitch - self.pose_ref.get("pitch_mean", 0.0)) > 12.0
        )
