"""Filesystem layout for affect data and models (mirrors eye/paths.py)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "affect"
MODELS_ROOT = ROOT / "models" / "affect"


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


def new_calib_dir(subject_id: str, data_root: Path | None = None) -> Path:
    return _unique_stamp_dir(subject_dir(subject_id, data_root), "calib")


def new_session_dir(subject_id: str, data_root: Path | None = None) -> Path:
    return _unique_stamp_dir(subject_dir(subject_id, data_root), "session")


def neutral_model_path(subject_id: str, models_root: Path | None = None) -> Path:
    return (models_root or MODELS_ROOT) / f"{subject_id}_neutral.json"


def affect_model_path(subject_id: str, models_root: Path | None = None) -> Path:
    return (models_root or MODELS_ROOT) / f"{subject_id}_affect.json"


def forget_subject(subject_id: str) -> list[Path]:
    """Delete affect calibration, models, and session data for a subject."""
    removed: list[Path] = []
    for root in (subject_dir(subject_id), MODELS_ROOT):
        if not root.exists():
            continue
        if root == MODELS_ROOT:
            for p in (
                neutral_model_path(subject_id),
                affect_model_path(subject_id),
            ):
                if p.is_file():
                    p.unlink()
                    removed.append(p)
        else:
            import shutil

            shutil.rmtree(root)
            removed.append(root)
    return removed
