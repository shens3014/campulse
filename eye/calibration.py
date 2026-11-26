"""Screen gaze mapping via standardized ridge regression."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from eye.config import EyeConfig
from eye.gaze import FEATURE_NAMES, FEATURE_NAMES_V1, gaze_feature_vector, gaze_feature_vector_v1


def deg_error(pred_xy: np.ndarray, true_xy: np.ndarray, screen_px: tuple[int, int], distance_cm: float) -> float:
    """Angular error in degrees for normalized [0,1] screen coords."""
    sw, sh = float(screen_px[0]), float(screen_px[1])
    ppi = 110.0
    dx_cm = (pred_xy[0] - true_xy[0]) * sw / ppi * 2.54
    dy_cm = (pred_xy[1] - true_xy[1]) * sh / ppi * 2.54
    dist = math.hypot(dx_cm, dy_cm)
    return math.degrees(math.atan2(dist, max(distance_cm, 1e-3)))


def screen_xy_to_angle_deg(
    screen_xy: tuple[float, float],
    screen_px: tuple[int, int],
    distance_cm: float,
    ppi: float = 110.0,
) -> tuple[float, float]:
    """Normalized screen point → horizontal/vertical visual angle from screen center."""
    sw, sh = float(screen_px[0]), float(screen_px[1])
    dx_cm = (screen_xy[0] - 0.5) * sw / ppi * 2.54
    dy_cm = (screen_xy[1] - 0.5) * sh / ppi * 2.54
    h = math.degrees(math.atan2(dx_cm, max(distance_cm, 1e-3)))
    v = math.degrees(math.atan2(dy_cm, max(distance_cm, 1e-3)))
    return h, v


def mad_mask(X: np.ndarray, n_mad: float = 3.0) -> np.ndarray:
    """Keep rows within n_mad of feature-wise median (C2)."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) == 0:
        return np.ones(len(X), dtype=bool)
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    mad = np.where(mad < 1e-8, 1.0, mad)
    z = np.abs(X - med) / (1.4826 * mad)
    return np.all(z <= n_mad, axis=1)


@dataclass
class CalibFitReport:
    alpha: float
    train_err_deg: float
    val_err_deg: float
    n_train: int
    n_val: int
    accepted: bool
    val_err_by_point: dict[int, float] = field(default_factory=dict)


class GazeModel:
    """Feature standardization + ridge regression for screen_x / screen_y."""

    kind = "gaze_ridge_v2"

    def __init__(
        self,
        subject_id: str,
        *,
        screen_px: tuple[int, int] = (1920, 1080),
        distance_cm: float = 55.0,
        alpha: float = 1.0,
        feature_names: list[str] | None = None,
        canthal_px_ref: float | None = None,
    ):
        self.subject_id = subject_id
        self.screen_px = (int(screen_px[0]), int(screen_px[1]))
        self.distance_cm = float(distance_cm)
        self.alpha = float(alpha)
        self.feature_names = list(feature_names or FEATURE_NAMES)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coef_x_: np.ndarray | None = None
        self.intercept_x_: float | None = None
        self.coef_y_: np.ndarray | None = None
        self.intercept_y_: float | None = None
        self.train_err_deg: float | None = None
        self.val_err_deg: float | None = None
        self.pose_ref: dict[str, float] | None = None
        self.trained_at: str | None = None
        self.canthal_px_ref: float | None = canthal_px_ref
        self.offset_xy: tuple[float, float] = (0.0, 0.0)

    @property
    def is_fitted(self) -> bool:
        return self.coef_x_ is not None and self.coef_y_ is not None

    @property
    def is_v1(self) -> bool:
        return self.feature_names == FEATURE_NAMES_V1 or (
            len(self.feature_names) == len(FEATURE_NAMES_V1)
            and self.feature_names[0] == "ix"
        )

    @staticmethod
    def _ridge(Xz: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
        y_mean = float(np.mean(y))
        yc = y - y_mean
        n = Xz.shape[1]
        coef = np.linalg.solve(Xz.T @ Xz + alpha * np.eye(n), Xz.T @ yc)
        return coef, y_mean

    def _standardize_fit(self, X: np.ndarray) -> np.ndarray:
        mean = X.mean(axis=0)
        scale = X.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        self.mean_ = mean
        self.scale_ = scale
        return (X - mean) / scale

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        point_ids: np.ndarray,
        val_mask: np.ndarray,
        alphas: tuple[float, ...] = (0.1, 1.0, 10.0),
        accept_err_deg: float = 5.0,
    ) -> CalibFitReport:
        """Fit on non-validation frames; leave-one-point CV among train points to pick alpha."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.ndim != 2 or y.shape[1] != 2:
            raise ValueError("X must be (N,F), y must be (N,2)")
        train_mask = ~val_mask
        if train_mask.sum() < 30:
            raise ValueError(f"Need >=30 train frames, got {int(train_mask.sum())}")

        X_train, y_train = X[train_mask], y[train_mask]
        ids_train = point_ids[train_mask]
        unique_pts = np.unique(ids_train)
        if len(unique_pts) < 3:
            raise ValueError("Need samples from at least 3 calibration points")

        best_alpha = alphas[0]
        best_cv = float("inf")
        for alpha in alphas:
            errs = []
            for hold in unique_pts:
                tr = ids_train != hold
                te = ids_train == hold
                if tr.sum() < 10 or te.sum() < 5:
                    continue
                mean = X_train[tr].mean(axis=0)
                scale = X_train[tr].std(axis=0)
                scale = np.where(scale < 1e-8, 1.0, scale)
                Xz = (X_train[tr] - mean) / scale
                cx, bx = self._ridge(Xz, y_train[tr, 0], alpha)
                cy, by = self._ridge(Xz, y_train[tr, 1], alpha)
                Xzte = (X_train[te] - mean) / scale
                pred = np.column_stack([Xzte @ cx + bx, Xzte @ cy + by])
                for p, t in zip(pred, y_train[te]):
                    errs.append(deg_error(p, t, self.screen_px, self.distance_cm))
            if errs:
                m = float(np.mean(errs))
                if m < best_cv:
                    best_cv = m
                    best_alpha = alpha

        self.alpha = float(best_alpha)
        Xz = self._standardize_fit(X_train)
        self.coef_x_, self.intercept_x_ = self._ridge(Xz, y_train[:, 0], self.alpha)
        self.coef_y_, self.intercept_y_ = self._ridge(Xz, y_train[:, 1], self.alpha)

        pred_tr = np.column_stack(
            [Xz @ self.coef_x_ + self.intercept_x_, Xz @ self.coef_y_ + self.intercept_y_]
        )
        train_errs = [
            deg_error(p, t, self.screen_px, self.distance_cm) for p, t in zip(pred_tr, y_train)
        ]
        self.train_err_deg = float(np.mean(train_errs)) if train_errs else float("nan")

        val_err = float("nan")
        val_err_by_point: dict[int, float] = {}
        n_val = int(val_mask.sum())
        if n_val > 0:
            pred_v = self.predict_many(X[val_mask], apply_offset=False)
            y_v = y[val_mask]
            ids_v = point_ids[val_mask]
            val_errs = [
                deg_error(p, t, self.screen_px, self.distance_cm)
                for p, t in zip(pred_v, y_v)
            ]
            val_err = float(np.mean(val_errs))
            for pid in np.unique(ids_v):
                m = ids_v == pid
                pe = [
                    deg_error(p, t, self.screen_px, self.distance_cm)
                    for p, t in zip(pred_v[m], y_v[m])
                ]
                val_err_by_point[int(pid)] = float(np.mean(pe)) if pe else float("nan")
        self.val_err_deg = val_err

        # Pose reference: yaw/pitch column indices
        try:
            yaw_i = self.feature_names.index("yaw")
            pitch_i = self.feature_names.index("pitch")
        except ValueError:
            yaw_i, pitch_i = 2, 3
        self.pose_ref = {
            "yaw_mean": float(np.mean(X_train[:, yaw_i])),
            "pitch_mean": float(np.mean(X_train[:, pitch_i])),
            "yaw_std": float(max(np.std(X_train[:, yaw_i]), 1e-3)),
            "pitch_std": float(max(np.std(X_train[:, pitch_i]), 1e-3)),
        }
        self.trained_at = datetime.now(timezone.utc).isoformat()
        self.offset_xy = (0.0, 0.0)

        accepted = bool(np.isfinite(val_err) and val_err <= accept_err_deg)
        return CalibFitReport(
            alpha=self.alpha,
            train_err_deg=self.train_err_deg,
            val_err_deg=val_err,
            n_train=int(train_mask.sum()),
            n_val=n_val,
            accepted=accepted,
            val_err_by_point=val_err_by_point,
        )

    def recenter(self, dx: float, dy: float) -> None:
        """One-point drift correction: accumulate constant screen-normalized offset."""
        self.offset_xy = (self.offset_xy[0] + float(dx), self.offset_xy[1] + float(dy))

    def clear_recenter(self) -> None:
        self.offset_xy = (0.0, 0.0)

    def predict(
        self,
        feats: np.ndarray | dict[str, float],
        *,
        apply_offset: bool = True,
    ) -> tuple[float, float]:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted")
        if isinstance(feats, dict):
            x = np.array([float(feats[n]) for n in self.feature_names], dtype=float)
        else:
            x = np.asarray(feats, dtype=float).ravel()
        Xz = self._standardize(x.reshape(1, -1))
        sx = float((Xz @ self.coef_x_).ravel()[0] + self.intercept_x_)
        sy = float((Xz @ self.coef_y_).ravel()[0] + self.intercept_y_)
        if apply_offset:
            sx += self.offset_xy[0]
            sy += self.offset_xy[1]
        return float(np.clip(sx, 0.0, 1.0)), float(np.clip(sy, 0.0, 1.0))

    def predict_many(self, X: np.ndarray, *, apply_offset: bool = True) -> np.ndarray:
        Xz = self._standardize(np.asarray(X, dtype=float))
        pred = np.column_stack(
            [Xz @ self.coef_x_ + self.intercept_x_, Xz @ self.coef_y_ + self.intercept_y_]
        )
        if apply_offset:
            pred = pred + np.array(self.offset_xy, dtype=float)
        return np.clip(pred, 0.0, 1.0)

    def predict_angle(self, feats: np.ndarray | dict[str, float]) -> tuple[float, float]:
        xy = self.predict(feats)
        return screen_xy_to_angle_deg(xy, self.screen_px, self.distance_cm)

    def drift_alert(self, yaw: float, pitch: float, hold_s: float, config: EyeConfig) -> bool:
        """Caller tracks continuous hold; this checks instantaneous deviation."""
        if not self.pose_ref:
            return False
        ym, pm = self.pose_ref["yaw_mean"], self.pose_ref["pitch_mean"]
        ys, ps = self.pose_ref["yaw_std"], self.pose_ref["pitch_std"]
        return (
            abs(yaw - ym) > config.pose_drift_std_mult * ys
            or abs(pitch - pm) > config.pose_drift_std_mult * ps
        )

    def save(self, path: Path | str) -> Path:
        if not self.is_fitted:
            raise RuntimeError("Refusing to save an unfitted model")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "kind": self.kind if not self.is_v1 else "gaze_ridge_v1",
            "subject_id": self.subject_id,
            "screen_px": list(self.screen_px),
            "distance_cm": self.distance_cm,
            "feature_names": self.feature_names,
            "mean": self.mean_.tolist(),
            "scale": self.scale_.tolist(),
            "coef_x": self.coef_x_.tolist(),
            "intercept_x": self.intercept_x_,
            "coef_y": self.coef_y_.tolist(),
            "intercept_y": self.intercept_y_,
            "alpha": self.alpha,
            "train_err_deg": self.train_err_deg,
            "val_err_deg": self.val_err_deg,
            "pose_ref": self.pose_ref,
            "trained_at": self.trained_at,
            "canthal_px_ref": self.canthal_px_ref,
            "offset_xy": list(self.offset_xy),
        }
        path.write_text(json.dumps(payload, indent=2))
        return path

    @classmethod
    def load(cls, path: Path | str) -> "GazeModel":
        path = Path(path)
        payload = json.loads(path.read_text())
        names = payload.get("feature_names")
        if names is None:
            # Infer from coef length
            n = len(payload["coef_x"])
            names = FEATURE_NAMES_V1 if n == len(FEATURE_NAMES_V1) else FEATURE_NAMES
        model = cls(
            payload["subject_id"],
            screen_px=tuple(payload.get("screen_px", [1920, 1080])),
            distance_cm=payload.get("distance_cm", 55.0),
            alpha=payload.get("alpha", 1.0),
            feature_names=names,
            canthal_px_ref=payload.get("canthal_px_ref"),
        )
        model.mean_ = np.asarray(payload["mean"], dtype=float)
        model.scale_ = np.asarray(payload["scale"], dtype=float)
        model.coef_x_ = np.asarray(payload["coef_x"], dtype=float)
        model.intercept_x_ = float(payload["intercept_x"])
        model.coef_y_ = np.asarray(payload["coef_y"], dtype=float)
        model.intercept_y_ = float(payload["intercept_y"])
        model.train_err_deg = payload.get("train_err_deg")
        model.val_err_deg = payload.get("val_err_deg")
        model.pose_ref = payload.get("pose_ref")
        model.trained_at = payload.get("trained_at")
        off = payload.get("offset_xy", [0.0, 0.0])
        model.offset_xy = (float(off[0]), float(off[1]))
        return model


def build_feature_row(
    iris_l: tuple[float, float] | None,
    iris_r: tuple[float, float] | None,
    yaw: float,
    pitch: float,
    *,
    v1_mean: tuple[float, float] | None = None,
    use_v1: bool = False,
) -> np.ndarray:
    """Build feature row. Prefer per-eye (v2); pass use_v1 / v1_mean for legacy models."""
    if use_v1:
        if v1_mean is None:
            if iris_l is None and iris_r is None:
                raise ValueError("Need iris")
            if iris_l is None:
                v1_mean = iris_r  # type: ignore[assignment]
            elif iris_r is None:
                v1_mean = iris_l
            else:
                v1_mean = (0.5 * (iris_l[0] + iris_r[0]), 0.5 * (iris_l[1] + iris_r[1]))
        assert v1_mean is not None
        return gaze_feature_vector_v1(v1_mean, yaw, pitch)
    return gaze_feature_vector(iris_l, iris_r, yaw, pitch)


def build_feature_row_from_mean(
    iris_rel: tuple[float, float], yaw: float, pitch: float
) -> np.ndarray:
    """Convenience for callers that only have binocular mean (maps into v2 by cloning)."""
    return gaze_feature_vector(iris_rel, iris_rel, yaw, pitch)
