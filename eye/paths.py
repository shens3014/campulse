"""Filesystem layout for eye data and models (mirrors bp/paths.py)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "eye"
MODELS_ROOT = ROOT / "models" / "eye"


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


def new_session_dir(subject_id: str, data_root: Path | None = None) -> Path:
    return _unique_stamp_dir(subject_dir(subject_id, data_root), "session")


def new_calib_dir(subject_id: str, data_root: Path | None = None) -> Path:
    return _unique_stamp_dir(subject_dir(subject_id, data_root), "calib")


def gaze_model_path(subject_id: str, models_root: Path | None = None) -> Path:
    return (models_root or MODELS_ROOT) / f"{subject_id}_gaze.json"


def landmarker_model_path(models_root: Path | None = None) -> Path:
    return (models_root or MODELS_ROOT) / "face_landmarker.task"


def iter_sessions(subject_id: str, data_root: Path | None = None):
    base = subject_dir(subject_id, data_root)
    if not base.is_dir():
        return
    for path in sorted(base.glob("session_*")):
        if path.is_dir():
            yield path
