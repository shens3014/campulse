#!/usr/bin/env python3
"""Train personal fatigue_ridge_v1 from KSS labels + window features (F1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train personal KSS fatigue ridge model.")
    p.add_argument("--subject", default="self")
    p.add_argument(
        "--sessions",
        type=Path,
        nargs="*",
        default=None,
        help="fusion session dirs with windows.csv + labels.jsonl",
    )
    p.add_argument("--min-spearman", type=float, default=0.5)
    p.add_argument("--dry-run", action="store_true", help="Only report label coverage")
    return p.parse_args()


def _load_kss_windows(session: Path) -> tuple[list[dict], list[float], list[float | None]]:
    import csv

    labels_path = session / "labels.jsonl"
    windows_path = session / "windows.csv"
    if not labels_path.is_file() or not windows_path.is_file():
        return [], [], []

    kss_labels: list[tuple[float, int, float | None]] = []
    for line in labels_path.read_text().splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("kind") != "kss":
            continue
        try:
            val = int(obj["value"])
        except (TypeError, ValueError, KeyError):
            continue
        if not 1 <= val <= 9:
            continue
        lat = obj.get("latency_s")
        if lat is not None and float(lat) > 30.0:
            continue
        kss_labels.append((float(obj["t"]), val, None if lat is None else float(lat)))
    if not kss_labels:
        return [], [], []

    rows = []
    with windows_path.open() as f:
        for r in csv.DictReader(f):
            rows.append(r)

    skip = {
        "t",
        "fatigue_value",
        "fatigue_level",
        "fatigue_conf",
        "fatigue_model",
        "fatigue_kss",
        "fatigue_fi",
        "fatigue_scale",
        "engagement_z",
        "load_z",
        "load_label",
        "load_conf",
        "valence_z",
        "arousal_z",
        "affect_label",
        "affect_conf",
        "affect_model",
        "stress_value",
        "stress_level",
        "stress_conf",
        "stress_model",
    }
    feats: list[dict] = []
    ys: list[float] = []
    rule_fis: list[float | None] = []
    for t, kss, _lat in kss_labels:
        candidates = [r for r in rows if float(r["t"]) <= t and float(r["t"]) >= t - 60.0]
        if not candidates:
            continue
        r = candidates[-1]
        feat: dict[str, float] = {}
        coverages = []
        for k, val in r.items():
            if k in skip or k.endswith("_cov"):
                if k.endswith("_cov") and val not in ("", None):
                    try:
                        coverages.append(float(val))
                    except ValueError:
                        pass
                continue
            if val == "" or val is None:
                continue
            try:
                feat[k] = float(val)
            except ValueError:
                continue
        if coverages and float(np_mean(coverages)) < 0.6:
            continue
        feats.append(feat)
        ys.append(float(kss))
        fi_raw = r.get("fatigue_fi") or r.get("fatigue_value")
        try:
            rule_fis.append(float(fi_raw) if fi_raw not in ("", None) else None)
        except ValueError:
            rule_fis.append(None)
    return feats, ys, rule_fis


def np_mean(xs: list[float]) -> float:
    return sum(xs) / max(len(xs), 1)


def main() -> int:
    args = parse_args()
    from fusion.model_fatigue import PersonalFatigueModel
    from fusion.paths import fatigue_model_path, subject_dir

    sessions = args.sessions
    if not sessions:
        root = subject_dir(args.subject)
        if not root.is_dir():
            print(f"No subject dir: {root}", file=sys.stderr)
            return 1
        sessions = sorted(
            [
                p
                for p in root.iterdir()
                if p.is_dir()
                and not p.name.startswith("breath_")
                and (p / "windows.csv").is_file()
            ]
        )

    all_feats: list[dict] = []
    all_kss: list[float] = []
    all_sess: list[str] = []
    all_rule: list[float] = []
    for sess in sessions:
        feats, ys, rule_fis = _load_kss_windows(Path(sess))
        print(f"{sess.name}: {len(ys)} KSS-aligned windows")
        for f, y, rf in zip(feats, ys, rule_fis):
            all_feats.append(f)
            all_kss.append(y)
            all_sess.append(Path(sess).name)
            all_rule.append(float(rf) if rf is not None else float("nan"))

    n_sess = len(set(all_sess))
    uniq = sorted({int(round(v)) for v in all_kss})
    print(f"Total: {len(all_kss)} samples across {n_sess} sessions; KSS values={uniq}")
    if args.dry_run:
        return 0 if len(all_kss) else 1

    if len(all_kss) < 8:
        print("Need more KSS-labeled windows (want ≥30 for enable).", file=sys.stderr)
        return 1

    model = PersonalFatigueModel(args.subject)
    rule_scores = all_rule if any(np_isfinite(v) for v in all_rule) else None
    report = model.fit(
        all_feats,
        all_kss,
        session_ids=all_sess,
        min_spearman=args.min_spearman,
        rule_scores=rule_scores,
    )
    path = fatigue_model_path(args.subject)
    model.save(path)
    print(json.dumps(report, indent=2))
    print(f"Wrote {path} enabled={model.enabled}")
    if model.enabled:
        return 0
    return 2


def np_isfinite(v: float) -> bool:
    return v == v and v not in (float("inf"), float("-inf"))


if __name__ == "__main__":
    raise SystemExit(main())
