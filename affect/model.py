"""Personal valence/arousal ridge model (affect_ridge_v1, §7.6 / E4)."""

from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from fusion.types import WindowFeatures

FEATURE_CANDIDATES = [
    "expr_valence_mean",
    "expr_valence_upper_mean",
    "smile_ratio",
    "duchenne_ratio",
    "frown_neg_ratio",
    "frown_effort_ratio",
    "sad_brow_ratio",
    "nose_wrinkle_rate",
    "lip_press_ratio",
    "facial_activity_med",
    "hr_gated",
    "rmssd",
    "blink_rate",
    "head_speed_mean",
    "pupil_resid",
    "cls_valence_mean",
    "cls_arousal_mean",
    "speech_ratio",
]


class PersonalAffectModel:
    def __init__(
        self,
        subject_id: str = "self",
        *,
        alpha: float = 1.0,
        feature_names: list[str] | None = None,
    ):
        self.subject_id = subject_id
        self.alpha = float(alpha)
        self.feature_names = list(feature_names or FEATURE_CANDIDATES)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self._fill_: np.ndarray | None = None
        self.coef_v_: np.ndarray | None = None
        self.intercept_v_: float | None = None
        self.coef_a_: np.ndarray | None = None
        self.intercept_a_: float | None = None
        self.trained_at: str | None = None
        self.n_samples = 0
        self.cv_spearman_v: float | None = None
        self.cv_spearman_a: float | None = None
        self.enabled = False
        self.report: dict[str, Any] | None = None

    @property
    def is_fitted(self) -> bool:
        return self.coef_v_ is not None and self.coef_a_ is not None

    @staticmethod
    def _ridge(Xz: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
        y_mean = float(np.mean(y))
        yc = y - y_mean
        xtx = Xz.T @ Xz + alpha * np.eye(Xz.shape[1])
        coef = np.linalg.solve(xtx, Xz.T @ yc)
        return coef, y_mean

    def _rows_to_X(self, rows: list[dict[str, float]]) -> np.ndarray:
        X = np.full((len(rows), len(self.feature_names)), np.nan, dtype=float)
        for i, r in enumerate(rows):
            for j, name in enumerate(self.feature_names):
                v = r.get(name)
                if v is not None and np.isfinite(v):
                    X[i, j] = float(v)
        return X

    def fit(
        self,
        feature_rows: list[dict[str, float]],
        valence: list[float],
        arousal: list[float],
        *,
        min_spearman: float = 0.4,
    ) -> dict[str, Any]:
        if len(feature_rows) < 8:
            raise ValueError("Need ≥8 SAM-labeled windows")
        if len(feature_rows) != len(valence) or len(valence) != len(arousal):
            raise ValueError("feature_rows and labels length mismatch")
        if not np.all(np.isfinite(valence)) or not np.all(np.isfinite(arousal)):
            raise ValueError("Labels must be finite")
        X = self._rows_to_X(feature_rows)
        X_raw = X.copy()
        y_v = np.asarray(valence, dtype=float)
        y_a = np.asarray(arousal, dtype=float)
        # Impute
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fill = np.nanmedian(X, axis=0)
        fill = np.where(np.isfinite(fill), fill, 0.0)
        inds = np.where(~np.isfinite(X))
        X = X.copy()
        X[inds] = np.take(fill, inds[1])
        mean = X.mean(axis=0)
        scale = X.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        Xz = (X - mean) / scale

        # Leave-one-out CV Spearman (cheap for small N)
        pred_v = np.zeros(len(Xz))
        pred_a = np.zeros(len(Xz))
        for i in range(len(Xz)):
            mask = np.ones(len(Xz), dtype=bool)
            mask[i] = False
            train, test = standardize(X_raw[mask], X_raw[i:i+1])
            cv, bv = self._ridge(train, y_v[mask], self.alpha)
            ca, ba = self._ridge(train, y_a[mask], self.alpha)
            pred_v[i] = float(test[0] @ cv + bv)
            pred_a[i] = float(test[0] @ ca + ba)

        sp_v = _spearman(pred_v, y_v)
        sp_a = _spearman(pred_a, y_a)

        coef_v, b_v = self._ridge(Xz, y_v, self.alpha)
        coef_a, b_a = self._ridge(Xz, y_a, self.alpha)
        self.mean_ = mean
        self.scale_ = scale
        self._fill_ = fill
        self.coef_v_ = coef_v
        self.intercept_v_ = b_v
        self.coef_a_ = coef_a
        self.intercept_a_ = b_a
        self.trained_at = datetime.now(timezone.utc).isoformat()
        self.n_samples = len(X)
        self.cv_spearman_v = sp_v
        self.cv_spearman_a = sp_a
        self.enabled = bool(
            sp_v is not None
            and sp_a is not None
            and sp_v >= min_spearman
            and sp_a >= min_spearman
        )
        self.report = {
            "n_samples": self.n_samples,
            "cv_spearman_v": sp_v,
            "cv_spearman_a": sp_a,
            "enabled": self.enabled,
            "alpha": self.alpha,
        }
        return self.report

    def predict(self, feats: WindowFeatures | dict[str, float]) -> dict[str, float] | None:
        if not self.is_fitted:
            return None
        if isinstance(feats, WindowFeatures):
            row = {k: fv.value for k, fv in feats.values.items()}
        else:
            row = feats
        x = np.array(
            [float(row.get(n) if row.get(n) is not None else np.nan) for n in self.feature_names],
            dtype=float,
        )
        inds = np.where(~np.isfinite(x))[0]
        x = x.copy()
        x[inds] = self._fill_[inds]
        xz = (x - self.mean_) / self.scale_
        return {
            "valence": float(xz @ self.coef_v_ + self.intercept_v_),
            "arousal": float(xz @ self.coef_a_ + self.intercept_a_),
        }

    def save(self, path: Path | str) -> Path:
        if not self.is_fitted:
            raise RuntimeError("Refusing to save unfitted affect model")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "kind": "affect_ridge_v1",
            "subject_id": self.subject_id,
            "alpha": self.alpha,
            "feature_names": self.feature_names,
            "mean": self.mean_.tolist(),
            "scale": self.scale_.tolist(),
            "fill": self._fill_.tolist(),
            "coef_v": self.coef_v_.tolist(),
            "intercept_v": self.intercept_v_,
            "coef_a": self.coef_a_.tolist(),
            "intercept_a": self.intercept_a_,
            "trained_at": self.trained_at,
            "n_samples": self.n_samples,
            "cv_spearman_v": self.cv_spearman_v,
            "cv_spearman_a": self.cv_spearman_a,
            "enabled": self.enabled,
            "report": self.report,
            "disclaimer": "research prototype, not a medical device",
        }
        path.write_text(json.dumps(payload, indent=2))
        return path

    @classmethod
    def load(cls, path: Path | str) -> "PersonalAffectModel":
        data = json.loads(Path(path).read_text())
        obj = cls(
            data["subject_id"],
            alpha=data.get("alpha", 1.0),
            feature_names=data.get("feature_names"),
        )
        obj.mean_ = np.asarray(data["mean"], dtype=float)
        obj.scale_ = np.asarray(data["scale"], dtype=float)
        obj._fill_ = np.asarray(data.get("fill", data["mean"]), dtype=float)
        obj.coef_v_ = np.asarray(data["coef_v"], dtype=float)
        obj.intercept_v_ = float(data["intercept_v"])
        obj.coef_a_ = np.asarray(data["coef_a"], dtype=float)
        obj.intercept_a_ = float(data["intercept_a"])
        obj.trained_at = data.get("trained_at")
        obj.n_samples = int(data.get("n_samples", 0))
        obj.cv_spearman_v = data.get("cv_spearman_v")
        obj.cv_spearman_a = data.get("cv_spearman_a")
        obj.enabled = bool(data.get("enabled", False))
        obj.report = data.get("report")
        return obj


from fusion.model_validation import spearman as _spearman, standardize
