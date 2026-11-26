"""CSV / JSON writers for affect frames and events."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

from affect.au_map import AU_NAMES
from affect.types import AffectFrame, ExpressionEvent

AU_CSV_COLS = [
    "au01",
    "au02",
    "au04",
    "au05",
    "au06",
    "au07",
    "au09",
    "au10",
    "au12",
    "au14",
    "au15",
    "au17",
    "au20",
    "au23_24",
    "au25_26",
    "au28",
    "au43",
]


def write_affect_frames_csv(path: Path | str, frames: Iterable[AffectFrame]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "frame_idx",
        "t",
        "valid",
        "upper_valid",
        "lower_valid",
        "reasons",
        *AU_CSV_COLS,
        "smile_asym",
        "expr_valence",
        "facial_activity",
        "proto_top",
        "proto_score",
        "cls_valence",
        "cls_arousal",
        "cls_top",
        "speech",
        "yawn",
    ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for fr in frames:
            row = {
                "frame_idx": fr.frame_idx,
                "t": f"{fr.t:.4f}",
                "valid": int(fr.valid),
                "upper_valid": int(fr.au.region_valid.get("upper", False)),
                "lower_valid": int(fr.au.region_valid.get("lower", False)),
                "reasons": ";".join(fr.reasons),
                "smile_asym": _fmt(fr.au.smile_asym),
                "expr_valence": _fmt(fr.expr_valence),
                "facial_activity": _fmt(fr.facial_activity),
                "speech": int(fr.speech),
                "yawn": int(fr.yawn),
            }
            for name, col in zip(AU_NAMES, AU_CSV_COLS):
                v = None
                if fr.au.act is not None:
                    from affect.au_map import AU_INDEX
                    import numpy as np

                    raw = fr.au.act[AU_INDEX[name]]
                    v = None if not np.isfinite(raw) else float(raw)
                row[col] = _fmt(v)
            if fr.proto:
                top = max(fr.proto.items(), key=lambda kv: kv[1])
                row["proto_top"] = top[0]
                row["proto_score"] = _fmt(top[1])
            else:
                row["proto_top"] = ""
                row["proto_score"] = ""
            if fr.cls:
                row["cls_valence"] = _fmt(fr.cls.get("valence"))
                row["cls_arousal"] = _fmt(fr.cls.get("arousal"))
                row["cls_top"] = fr.cls.get("top", "")
            else:
                row["cls_valence"] = ""
                row["cls_arousal"] = ""
                row["cls_top"] = ""
            w.writerow(row)
    return path


def write_affect_events_csv(path: Path | str, events: Iterable[ExpressionEvent]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "kind",
        "t_start",
        "t_apex",
        "t_end",
        "peak",
        "asym",
        "speech_overlap",
        "subtype",
        "sustained",
        "low_confidence",
    ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for e in events:
            w.writerow(
                {
                    "kind": e.kind,
                    "t_start": f"{e.t_start:.4f}",
                    "t_apex": f"{e.t_apex:.4f}",
                    "t_end": f"{e.t_end:.4f}",
                    "peak": f"{e.peak:.4f}",
                    "asym": _fmt(e.asym),
                    "speech_overlap": f"{e.speech_overlap:.4f}",
                    "subtype": e.subtype or "",
                    "sustained": int(e.sustained),
                    "low_confidence": int(e.low_confidence),
                }
            )
    return path


def write_affect_summary_json(path: Path | str, summary: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2))
    return path


def _fmt(v) -> str:
    if v is None:
        return ""
    return f"{float(v):.6g}"
