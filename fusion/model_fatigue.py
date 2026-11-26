"""Personal KSS ridge model for A2 stage-2 (docs/fatigue_personal_design.md)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from fusion.types import WindowFeatures

FEATURE_CANDIDATES = [
    "perclos",
    "blink_dur_mean",
    "opening_s_mean",
    "long_closure_rate",
    "yawn_rate",
    "nod_rate",
    "gaze_offscreen_ratio",
    "blink_rate",
    "blink_dur_p90",
    "hr_gated",
    "rmssd",
]

DISCLAIMER = (
    "Research prototype only. Not a medical device. "
    "Not validated for driving or safety-critical drowsiness detection."
)


def fi_to_kss(fi: float) -> float:
    """Heuristic piecewise-linear FI → KSS map (§6.3)."""
    x = float(fi)
    knots = [(0.0, 3.0), (1.0, 5.0), (2.0, 7.0), (3.0, 9.0)]
    if x <= knots[0][0]:
        return knots[0][1]
    if x >= knots[-1][0]:
        return knots[-1][1]
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if x0 <= x <= x1:
            t = (x - x0) / max(x1 - x0, 1e-9)
            return float(np.clip(y0 + t * (y1 - y0), 1.0, 9.0))
    return float(np.clip(x, 1.0, 9.0))


from fusion.model_validation import spearman as _spearman, standardize


class PersonalFatigueModel:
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
        self.coef_kss_: np.ndarray | None = None
        self.intercept_kss_: float | None = None
        self.trained_at: str | None = None
        self.n_samples = 0
        self.n_sessions = 0
        self.kss_unique: list[int] = []
        self.cv_spearman: float | None = None
        self.cv_spearman_rule: float | None = None
        self.enabled = False
        self.report: dict[str, Any] | None = None

    @property
    def is_fitted(self) -> bool:
        return self.coef_kss_ is not None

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
        kss: list[float],
        *,
        session_ids: list[str] | None = None,
        min_spearman: float = 0.5,
        require_better_than_rule: bool = True,
        rule_scores: list[float] | None = None,
        min_samples: int = 30,
        min_sessions: int = 6,
        min_kss_unique: int = 4,
        better_margin: float = 0.02,
    ) -> dict[str, Any]:
        y = np.asarray(kss, dtype=float)
        if len(feature_rows) != len(y):
            raise ValueError("feature_rows and kss length mismatch")
        if not np.all(np.isfinite(y)):
            raise ValueError("KSS labels must be finite")
        if len(y) < 3:
            raise ValueError("Need at least 3 labeled windows")
        if session_ids is None:
            session_ids = ["s0"] * len(y)
        if len(session_ids) != len(y):
            raise ValueError("session_ids length mismatch")

        uniq_sess = sorted(set(session_ids))
        uniq_kss = sorted({int(round(v)) for v in y if np.isfinite(v)})
        self.n_samples = len(y)
        self.n_sessions = len(uniq_sess)
        self.kss_unique = uniq_kss

        X = self._rows_to_X(feature_rows)
        X_raw = X.copy()
        with np.errstate(all="ignore"):
            fill = np.nanmedian(X, axis=0)
        fill = np.where(np.isfinite(fill), fill, 0.0)
        X = X.copy()
        inds = np.where(~np.isfinite(X))
        X[inds] = np.take(fill, inds[1])
        mean = X.mean(axis=0)
        scale = X.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        Xz = (X - mean) / scale

        # Leave-one-session-out CV
        pred = np.full(len(y), np.nan)
        for sid in uniq_sess:
            mask = np.array([s != sid for s in session_ids], dtype=bool)
            if mask.sum() < 3 or (~mask).sum() < 1:
                continue
            train, test = standardize(X_raw[mask], X_raw[~mask])
            coef, b = self._ridge(train, y[mask], self.alpha)
            pred[~mask] = test @ coef + b
        ok = np.isfinite(pred)
        sp = _spearman(pred[ok], y[ok]) if ok.sum() >= 3 else None

        sp_rule = None
        if rule_scores is not None and len(rule_scores) == len(y):
            rs = np.asarray(rule_scores, dtype=float)
            # If rule_scores look like FI (can be outside 1-9), map to KSS
            if np.any(np.isfinite(rs)) and (np.max(np.abs(rs[np.isfinite(rs)])) > 9.5 or np.min(rs[np.isfinite(rs)]) < 0.5):
                rs = np.asarray([fi_to_kss(float(v)) for v in rs], dtype=float)
            sp_rule = _spearman(rs[ok], y[ok]) if ok.sum() >= 3 else None

        coef, b = self._ridge(Xz, y, self.alpha)
        self.mean_ = mean
        self.scale_ = scale
        self._fill_ = fill
        self.coef_kss_ = coef
        self.intercept_kss_ = b
        self.trained_at = datetime.now(timezone.utc).isoformat()
        self.cv_spearman = sp
        self.cv_spearman_rule = sp_rule

        diversity_ok = (
            self.n_samples >= min_samples
            and self.n_sessions >= min_sessions
            and len(uniq_kss) >= min_kss_unique
        )
        spearman_ok = sp is not None and sp >= min_spearman
        better_ok = not require_better_than_rule
        if require_better_than_rule and sp_rule is not None and sp is not None:
            better_ok = sp >= sp_rule + better_margin

        self.enabled = bool(diversity_ok and spearman_ok and better_ok)
        self.report = {
            "n_samples": self.n_samples,
            "n_sessions": self.n_sessions,
            "kss_unique": uniq_kss,
            "cv_spearman": sp,
            "cv_spearman_rule": sp_rule,
            "diversity_ok": diversity_ok,
            "spearman_ok": spearman_ok,
            "better_than_rule": better_ok,
            "enabled": self.enabled,
            "alpha": self.alpha,
        }
        return self.report

    def predict(self, feats: WindowFeatures | dict[str, float]) -> float | None:
        out = self.predict_with_contributors(feats)
        return None if out is None else out[0]

    def predict_with_contributors(
        self, feats: WindowFeatures | dict[str, float]
    ) -> tuple[float, list[tuple[str, float]]] | None:
        if not self.is_fitted or self.coef_kss_ is None:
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
        kss_hat = float(np.clip(xz @ self.coef_kss_ + self.intercept_kss_, 1.0, 9.0))
        contrib = [
            (name, float(self.coef_kss_[j] * xz[j]))
            for j, name in enumerate(self.feature_names)
        ]
        contrib.sort(key=lambda t: abs(t[1]), reverse=True)
        return kss_hat, contrib[:3]

    def save(self, path: Path | str) -> Path:
        if not self.is_fitted:
            raise RuntimeError("Refusing to save unfitted fatigue model")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "kind": "fatigue_ridge_v1",
            "subject_id": self.subject_id,
            "alpha": self.alpha,
            "feature_names": self.feature_names,
            "mean": self.mean_.tolist(),
            "scale": self.scale_.tolist(),
            "fill": self._fill_.tolist(),
            "coef_kss": self.coef_kss_.tolist(),
            "intercept_kss": self.intercept_kss_,
            "trained_at": self.trained_at,
            "n_samples": self.n_samples,
            "n_sessions": self.n_sessions,
            "kss_unique": self.kss_unique,
            "cv_spearman": self.cv_spearman,
            "cv_spearman_rule": self.cv_spearman_rule,
            "enabled": self.enabled,
            "report": self.report,
            "disclaimer": DISCLAIMER,
        }
        path.write_text(json.dumps(payload, indent=2))
        return path

    @classmethod
    def load(cls, path: Path | str) -> "PersonalFatigueModel":
        data = json.loads(Path(path).read_text())
        if data.get("kind") not in (None, "fatigue_ridge_v1"):
            raise ValueError(f"Unexpected fatigue model kind: {data.get('kind')}")
        obj = cls(
            data.get("subject_id", "self"),
            alpha=float(data.get("alpha", 1.0)),
            feature_names=data.get("feature_names"),
        )
        obj.mean_ = np.asarray(data["mean"], dtype=float)
        obj.scale_ = np.asarray(data["scale"], dtype=float)
        obj._fill_ = np.asarray(data.get("fill", data["mean"]), dtype=float)
        obj.coef_kss_ = np.asarray(data["coef_kss"], dtype=float)
        obj.intercept_kss_ = float(data["intercept_kss"])
        obj.trained_at = data.get("trained_at")
        obj.n_samples = int(data.get("n_samples", 0))
        obj.n_sessions = int(data.get("n_sessions", 0))
        obj.kss_unique = list(data.get("kss_unique") or [])
        obj.cv_spearman = data.get("cv_spearman")
        obj.cv_spearman_rule = data.get("cv_spearman_rule")
        obj.enabled = bool(data.get("enabled", False))
        obj.report = data.get("report")
        return obj
