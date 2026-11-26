"""Personal baseline with robust z-scores (§4.5)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from fusion.config import BaselineConfig, FusionConfig
from fusion.paths import MODELS_ROOT, baseline_path
from fusion.types import WindowFeatures

Bucket = Literal["global", "morning", "afternoon", "evening"]


def time_bucket(hour: int | None = None) -> Bucket:
    if hour is None:
        hour = datetime.now().hour
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 18:
        return "afternoon"
    return "evening"


@dataclass
class FeatureStats:
    median: float
    mad: float
    n: int

    def to_dict(self) -> dict[str, float | int]:
        return {"median": self.median, "mad": self.mad, "n": self.n}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FeatureStats":
        return cls(median=float(d["median"]), mad=float(d["mad"]), n=int(d.get("n", 0)))


def _robust_stats(xs: list[float]) -> FeatureStats | None:
    arr = np.asarray([x for x in xs if x is not None and np.isfinite(x)], dtype=float)
    if len(arr) < 3:
        return None
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return FeatureStats(median=med, mad=mad if mad > 0 else 0.0, n=len(arr))


class PersonalBaseline:
    def __init__(
        self,
        subject_id: str = "self",
        config: FusionConfig | BaselineConfig | None = None,
    ):
        if isinstance(config, FusionConfig):
            self.cfg = config.baseline
        else:
            self.cfg = config or BaselineConfig()
        self.subject_id = subject_id
        self.session_values: dict[str, list[float]] = {}
        self.session_started_t: float | None = None
        self.cross: dict[str, dict[str, FeatureStats]] = {
            "global": {},
            "morning": {},
            "afternoon": {},
            "evening": {},
        }
        self.n_windows = 0
        self.updated_at: str | None = None
        # Rolling raw samples for cross-session (feature -> list)
        self._cross_samples: dict[str, dict[str, list[float]]] = {
            "global": {},
            "morning": {},
            "afternoon": {},
            "evening": {},
        }

    def start_session(self, t0: float = 0.0) -> None:
        self.session_started_t = t0
        self.session_values.clear()

    def in_baseline_period(self, t: float) -> bool:
        if self.session_started_t is None:
            return False
        return (t - self.session_started_t) <= self.cfg.baseline_s

    def observe(self, feats: WindowFeatures, *, hour: int | None = None, rest: bool = False) -> None:
        """Accumulate session baseline; if rest/KSS-calm, also cross-session."""
        if self.session_started_t is None:
            self.session_started_t = feats.t
        for name, fv in feats.values.items():
            if fv.value is None or not np.isfinite(fv.value):
                continue
            if self.in_baseline_period(feats.t) or rest:
                self.session_values.setdefault(name, []).append(float(fv.value))
            if rest:
                bucket = time_bucket(hour)
                for b in ("global", bucket):
                    self._cross_samples[b].setdefault(name, []).append(float(fv.value))
                    # Cap
                    if len(self._cross_samples[b][name]) > self.cfg.baseline_max_windows:
                        self._cross_samples[b][name] = self._cross_samples[b][name][
                            -self.cfg.baseline_max_windows :
                        ]
                self.n_windows = max(
                    self.n_windows, len(self._cross_samples["global"].get(name, []))
                )
                st = _robust_stats(self._cross_samples["global"].get(name, []))
                if st:
                    self.cross["global"][name] = st
                st_b = _robust_stats(self._cross_samples[bucket].get(name, []))
                if st_b:
                    self.cross[bucket][name] = st_b
                self.updated_at = datetime.now(timezone.utc).isoformat()

    def _stats_for(self, name: str, hour: int | None = None) -> FeatureStats | None:
        bucket = time_bucket(hour)
        # Prefer cross-session when enough windows
        if self.n_windows >= self.cfg.min_cross_session_windows:
            st = self.cross.get(bucket, {}).get(name)
            if st and st.n >= self.cfg.min_bucket_windows:
                return st
            st = self.cross.get("global", {}).get(name)
            if st and st.n >= self.cfg.min_cross_session_windows:
                return st
        # Session baseline
        xs = self.session_values.get(name, [])
        return _robust_stats(xs)

    def ready(self, required: list[str] | None = None) -> bool:
        names = required or list(self.session_values.keys()) or list(
            self.cross.get("global", {}).keys()
        )
        if not names:
            return False
        ok = 0
        for n in names:
            if self._stats_for(n) is not None:
                ok += 1
        return ok >= max(1, len(names) // 2)

    def z(self, name: str, value: float | None, *, hour: int | None = None) -> float | None:
        if value is None or not np.isfinite(value):
            return None
        st = self._stats_for(name, hour=hour)
        if st is None:
            return None
        denom = 1.4826 * st.mad + self.cfg.epsilon
        z = (float(value) - st.median) / denom
        return float(np.clip(z, -self.cfg.z_clip, self.cfg.z_clip))

    def z_map(
        self, feats: WindowFeatures, *, hour: int | None = None
    ) -> dict[str, float | None]:
        return {k: self.z(k, fv.value, hour=hour) for k, fv in feats.values.items()}

    def to_dict(self) -> dict[str, Any]:
        buckets = {}
        for b, feats in self.cross.items():
            buckets[b] = {k: v.to_dict() for k, v in feats.items()}
        return {
            "kind": "fusion_baseline_v1",
            "subject_id": self.subject_id,
            "updated_at": self.updated_at,
            "n_windows": self.n_windows,
            "buckets": buckets,
            "feature_version": "fusion_features_v1",
            "samples": {
                b: {k: v[-self.cfg.baseline_max_windows :] for k, v in feats.items()}
                for b, feats in self._cross_samples.items()
            },
        }

    def save(self, path: Path | str | None = None) -> Path:
        path = Path(path) if path else baseline_path(self.subject_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(
        cls,
        subject_id: str,
        path: Path | str | None = None,
        config: FusionConfig | BaselineConfig | None = None,
    ) -> "PersonalBaseline":
        path = Path(path) if path else baseline_path(subject_id)
        obj = cls(subject_id, config)
        if not path.is_file():
            return obj
        data = json.loads(path.read_text())
        obj.n_windows = int(data.get("n_windows", 0))
        obj.updated_at = data.get("updated_at")
        for b, feats in (data.get("buckets") or {}).items():
            if b not in obj.cross:
                continue
            obj.cross[b] = {k: FeatureStats.from_dict(v) for k, v in feats.items()}
        for b, feats in (data.get("samples") or {}).items():
            if b not in obj._cross_samples:
                continue
            obj._cross_samples[b] = {k: list(v) for k, v in feats.items()}
        return obj
