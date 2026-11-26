#!/usr/bin/env python3
"""Train personal affect_ridge_v1 from SAM labels + window features (E4)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train personal valence/arousal ridge model.")
    p.add_argument("--subject", default="self")
    p.add_argument(
        "--sessions",
        type=Path,
        nargs="*",
        default=None,
        help="fusion/affect session dirs containing windows.csv + labels.jsonl",
    )
    p.add_argument("--min-spearman", type=float, default=0.4)
    return p.parse_args()


def _load_labeled_windows(session: Path) -> tuple[list[dict], list[float], list[float]]:
    import csv

    labels_path = session / "labels.jsonl"
    windows_path = session / "windows.csv"
    if not labels_path.is_file() or not windows_path.is_file():
        return [], [], []
    sams = []
    for line in labels_path.read_text().splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("kind") != "sam":
            continue
        val = obj.get("detail") or obj.get("value") or {}
        if isinstance(val, dict):
            sams.append((float(obj["t"]), int(val["valence"]), int(val["arousal"])))
    if not sams:
        return [], [], []
    rows = []
    with windows_path.open() as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    feats, ys_v, ys_a = [], [], []
    for t, v, a in sams:
        # window ending at or just before label, looking back ~60s center
        candidates = [r for r in rows if float(r["t"]) <= t and float(r["t"]) >= t - 60.0]
        if not candidates:
            continue
        # take last window before label
        r = candidates[-1]
        feat = {}
        for k, val in r.items():
            if k.endswith("_cov") or k in (
                "t",
                "fatigue_value",
                "fatigue_level",
                "fatigue_conf",
                "engagement_z",
                "load_z",
                "load_label",
                "load_conf",
                "valence_z",
                "arousal_z",
                "affect_label",
                "affect_conf",
                "affect_model",
                "affect_top3",
            ):
                continue
            if val == "" or val is None:
                continue
            try:
                feat[k] = float(val)
            except ValueError:
                continue
        feats.append(feat)
        # SAM 1-9 → roughly center at 5 as zero; keep raw for regression target
        ys_v.append((v - 5) / 4.0)
        ys_a.append((a - 5) / 4.0)
    return feats, ys_v, ys_a


def main() -> int:
    args = parse_args()
    from affect.model import PersonalAffectModel
    from affect.paths import affect_model_path
    from fusion.paths import subject_dir

    sessions = args.sessions
    if not sessions:
        base = subject_dir(args.subject)
        sessions = []
        if base.is_dir():
            sessions = sorted(
                [p for p in base.iterdir() if p.is_dir() and (p.name.startswith("fusion_") or p.name.startswith("affect_"))]
            )
    all_f, all_v, all_a = [], [], []
    for s in sessions:
        f, v, a = _load_labeled_windows(Path(s))
        all_f.extend(f)
        all_v.extend(v)
        all_a.extend(a)
        print(f"{s}: {len(f)} SAM windows")
    if len(all_f) < 8:
        print(f"Need ≥8 labeled windows, got {len(all_f)}", file=sys.stderr)
        return 1
    model = PersonalAffectModel(args.subject)
    report = model.fit(all_f, all_v, all_a, min_spearman=args.min_spearman)
    out = affect_model_path(args.subject)
    model.save(out)
    print(json.dumps(report, indent=2))
    print(f"Saved {out} enabled={model.enabled}")
    return 0 if model.enabled else 2


if __name__ == "__main__":
    raise SystemExit(main())
