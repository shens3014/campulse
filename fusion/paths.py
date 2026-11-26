"""Filesystem layout for fusion data and models (mirrors eye/paths.py)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "fusion"
MODELS_ROOT = ROOT / "models" / "fusion"


def subject_dir(subject_id: str, data_root: Path | None = None) -> Path:
    return (data_root or DATA_ROOT) / "subjects" / subject_id


def _unique_stamp_dir(base: Path, prefix: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"{prefix}_{stamp}"
    suffix = 1
    while path.exists():
        path = base / f"{prefix}_{stamp}_{suffix:02d}"
        suffix += 1
    path.mkdir(parents=True, exist_ok=False)
    return path


def new_session_dir(
    subject_id: str,
    kind: str = "fusion",
    data_root: Path | None = None,
) -> Path:
    return _unique_stamp_dir(subject_dir(subject_id, data_root), kind)


def baseline_path(subject_id: str, models_root: Path | None = None) -> Path:
    return (models_root or MODELS_ROOT) / f"{subject_id}_baseline.json"


def fatigue_model_path(subject_id: str, models_root: Path | None = None) -> Path:
    return (models_root or MODELS_ROOT) / f"{subject_id}_fatigue.json"


def load_model_path(subject_id: str, models_root: Path | None = None) -> Path:
    return (models_root or MODELS_ROOT) / f"{subject_id}_load.json"


def affect_model_path(subject_id: str, models_root: Path | None = None) -> Path:
    """Personal affect ridge lives under models/affect/ (affect.paths)."""
    from affect.paths import affect_model_path as _p

    return _p(subject_id)
