"""Per-subject ridge regression for SBP/DBP from BVP features."""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from bp.features import FEATURE_NAMES, _safe_float


@dataclass
class FitReport:
    n_samples: int
    n_used: int
    sbp_mae: float | None
    dbp_mae: float | None
    sbp_me: float | None
    dbp_me: float | None
    alpha: float
    min_sqi: float
    evaluation: str = "training_only_not_generalization"


class PersonalBPModel:
    """Standardize features, then ridge-regress SBP and DBP separately."""

    def __init__(
        self,
        subject_id: str,
        *,
        alpha: float = 1.0,
        min_sqi: float = 0.5,
        feature_names: list[str] | None = None,
    ):
        self.subject_id = subject_id
        self.alpha = float(alpha)
        self.min_sqi = float(min_sqi)
        self.feature_names = list(feature_names or FEATURE_NAMES)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coef_sbp_: np.ndarray | None = None
        self.intercept_sbp_: float | None = None
        self.coef_dbp_: np.ndarray | None = None
        self.intercept_dbp_: float | None = None
        self.trained_at: str | None = None
        self.n_samples: int = 0
        self.report: dict[str, Any] | None = None

    def _row_vector(self, feats: dict[str, float]) -> np.ndarray:
        return np.array([_safe_float(feats.get(name)) for name in self.feature_names], dtype=float)

    @property
    def is_fitted(self) -> bool:
        return self.coef_sbp_ is not None and self.coef_dbp_ is not None

    def _design(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Impute NaN with column medians (fit) or stored means (predict path uses mean_)."""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return X, np.isnan(X)

    def _fit_impute_stats(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            col_median = np.nanmedian(X, axis=0)
        col_median = np.where(np.isfinite(col_median), col_median, 0.0)
        inds = np.where(np.isnan(X))
        X = X.copy()
        X[inds] = np.take(col_median, inds[1])
        return X, col_median

    def _apply_impute(self, X: np.ndarray, fill: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float).copy()
        if X.ndim == 1:
            X = X.reshape(1, -1)
        inds = np.where(~np.isfinite(X))
        X[inds] = np.take(fill, inds[1])
        return X

    @staticmethod
    def _ridge(Xz: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
        # Center y; X already standardized (approx zero mean)
        y_mean = float(np.mean(y))
        yc = y - y_mean
        n_features = Xz.shape[1]
        xtx = Xz.T @ Xz + alpha * np.eye(n_features)
        xty = Xz.T @ yc
        coef = np.linalg.solve(xtx, xty)
        return coef, y_mean

    def fit(
        self,
        feature_rows: list[dict[str, float]],
        sbp: list[float],
        dbp: list[float],
    ) -> FitReport:
        if len(feature_rows) != len(sbp) or len(sbp) != len(dbp):
            raise ValueError("feature_rows, sbp, dbp length mismatch")
        if len(feature_rows) < 3:
            raise ValueError("Need at least 3 calibrated sessions to fit a personal model")

        X = np.vstack([self._row_vector(r) for r in feature_rows])
        # Optional SQI filter
        sqi_idx = self.feature_names.index("sqi") if "sqi" in self.feature_names else None
        mask = np.ones(len(X), dtype=bool)
        if sqi_idx is not None:
            sqi = X[:, sqi_idx]
            ok = np.isfinite(sqi) & (sqi >= self.min_sqi)
            # Keep rows with missing SQI only if everything else is usable
            missing = ~np.isfinite(sqi)
            mask = ok | missing
        X = X[mask]
        y_sbp = np.asarray(sbp, dtype=float)[mask]
        y_dbp = np.asarray(dbp, dtype=float)[mask]
        if len(X) < 3:
            raise ValueError(
                f"After SQI>={self.min_sqi} filter, only {len(X)} samples left (need >=3)"
            )

        X_imp, fill = self._fit_impute_stats(X)
        mean = X_imp.mean(axis=0)
        scale = X_imp.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        Xz = (X_imp - mean) / scale

        coef_s, b_s = self._ridge(Xz, y_sbp, self.alpha)
        coef_d, b_d = self._ridge(Xz, y_dbp, self.alpha)

        self.mean_ = mean
        self.scale_ = scale
        self._fill_ = fill
        self.coef_sbp_ = coef_s
        self.intercept_sbp_ = b_s
        self.coef_dbp_ = coef_d
        self.intercept_dbp_ = b_d
        self.trained_at = datetime.now(timezone.utc).isoformat()
        self.n_samples = int(len(X))

        pred_s = Xz @ coef_s + b_s
        pred_d = Xz @ coef_d + b_d
        report = FitReport(
            n_samples=len(feature_rows),
            n_used=int(len(X)),
            sbp_mae=float(np.mean(np.abs(pred_s - y_sbp))),
            dbp_mae=float(np.mean(np.abs(pred_d - y_dbp))),
            sbp_me=float(np.mean(pred_s - y_sbp)),
            dbp_me=float(np.mean(pred_d - y_dbp)),
            alpha=self.alpha,
            min_sqi=self.min_sqi,
        )
        self.report = asdict(report)
        return report

    def predict(self, feats: dict[str, float] | np.ndarray) -> dict[str, float]:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted")
        if isinstance(feats, dict):
            x = self._row_vector(feats)
        else:
            x = np.asarray(feats, dtype=float).ravel()
        X = self._apply_impute(x.reshape(1, -1), self._fill_)
        Xz = (X - self.mean_) / self.scale_
        sbp = float((Xz @ self.coef_sbp_).ravel()[0] + self.intercept_sbp_)
        dbp = float((Xz @ self.coef_dbp_).ravel()[0] + self.intercept_dbp_)
        sqi = float(feats.get("sqi", float("nan"))) if isinstance(feats, dict) else float("nan")
        return {
            "sbp": sbp,
            "dbp": dbp,
            "sqi": sqi,
            "accepted": bool(np.isfinite(sqi) and sqi >= self.min_sqi),
        }

    def save(self, path: Path | str) -> Path:
        if not self.is_fitted:
            raise RuntimeError("Refusing to save an unfitted model")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "subject_id": self.subject_id,
            "alpha": self.alpha,
            "min_sqi": self.min_sqi,
            "feature_names": self.feature_names,
            "mean": self.mean_.tolist(),
            "scale": self.scale_.tolist(),
            "fill": self._fill_.tolist(),
            "coef_sbp": self.coef_sbp_.tolist(),
            "intercept_sbp": self.intercept_sbp_,
            "coef_dbp": self.coef_dbp_.tolist(),
            "intercept_dbp": self.intercept_dbp_,
            "trained_at": self.trained_at,
            "n_samples": self.n_samples,
            "report": self.report,
            "disclaimer": (
                "Research prototype only. Not a medical device. "
                "Requires ongoing cuff recalibration."
            ),
        }
        path.write_text(json.dumps(payload, indent=2))
        return path

    @classmethod
    def load(cls, path: Path | str) -> "PersonalBPModel":
        path = Path(path)
        payload = json.loads(path.read_text())
        model = cls(
            payload["subject_id"],
            alpha=payload.get("alpha", 1.0),
            min_sqi=payload.get("min_sqi", 0.5),
            feature_names=payload.get("feature_names", FEATURE_NAMES),
        )
        model.mean_ = np.asarray(payload["mean"], dtype=float)
        model.scale_ = np.asarray(payload["scale"], dtype=float)
        model._fill_ = np.asarray(payload.get("fill", payload["mean"]), dtype=float)
        model.coef_sbp_ = np.asarray(payload["coef_sbp"], dtype=float)
        model.intercept_sbp_ = float(payload["intercept_sbp"])
        model.coef_dbp_ = np.asarray(payload["coef_dbp"], dtype=float)
        model.intercept_dbp_ = float(payload["intercept_dbp"])
        model.trained_at = payload.get("trained_at")
        model.n_samples = int(payload.get("n_samples", 0))
        model.report = payload.get("report")
        return model
