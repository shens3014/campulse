"""Ensure repo root and optional .vendor are importable under pytest."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / ".vendor"):
    s = str(path)
    if path.is_dir() and s not in sys.path:
        sys.path.insert(0, s)
