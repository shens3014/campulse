#!/usr/bin/env python3
"""Train a personal SBP/DBP model from collected cuff-calibrated sessions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bp.features import (
    FEATURE_NAMES,
    FEATURE_NAMES_V2,
    extract_features_from_session,
    write_features_json,
)
from bp.model import PersonalBPModel
from bp.paths import DATA_ROOT, MODELS_ROOT, iter_sessions, model_path, subject_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fit per-subject ridge BP model from calibration sessions."
    )
    p.add_argument("--subject", default="self", help="Subject id (default: self)")
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--models-root", type=Path, default=None)
    p.add_argument("--alpha", type=float, default=1.0, help="Ridge penalty (default: 1)")
    p.add_argument(
        "--min-sqi",
        type=float,
        default=0.5,
        help="Drop sessions with SQI below this (default: 0.5)",
    )
    p.add_argument(
        "--min-sessions",
        type=int,
        default=5,
        help="Refuse to train below this count (default: 5; math needs >=3)",
    )
    p.add_argument(
        "--features",
        choices=("v1", "v2"),
        default="v1",
        help="Use features.json (v1) or features_v2.json (v2 / gated)",
    )
    p.add_argument(
        "--max-artifact-ratio",
        type=float,
        default=0.3,
        help="When --features v2, drop sessions above this artifact_ratio (default 0.3)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    data_root = args.data_root.expanduser().resolve() if args.data_root else DATA_ROOT
    models_root = (
        args.models_root.expanduser().resolve() if args.models_root else MODELS_ROOT
    )

    feature_rows = []
    sbps = []
    dbps = []
    used_sessions = []

    sessions = list(iter_sessions(args.subject, data_root))
    if not sessions:
        print(
            f"No sessions found at {subject_dir(args.subject, data_root)}\n"
            f"Collect data first:\n"
            f"  python scripts/collect_bp_session.py --subject {args.subject}",
            file=sys.stderr,
        )
        return 1

    for session in sessions:
        meta_path = session / "meta.json"
        if not meta_path.is_file():
            print(f"Skip {session.name}: no meta.json", file=sys.stderr)
            continue
        meta = json.loads(meta_path.read_text())
        cuff = meta.get("cuff") or {}
        sbp, dbp = cuff.get("sbp"), cuff.get("dbp")
        if sbp is None or dbp is None:
            print(f"Skip {session.name}: missing cuff labels", file=sys.stderr)
            continue

        if args.features == "v2":
            feat_path = session / "features_v2.json"
            if not feat_path.is_file():
                print(
                    f"Skip {session.name}: no features_v2.json "
                    "(run scripts/regate_bp_sessions.py)",
                    file=sys.stderr,
                )
                continue
            feats = json.loads(feat_path.read_text())
            ar = float(feats.get("artifact_ratio") or 0.0)
            if ar > args.max_artifact_ratio:
                print(
                    f"Skip {session.name}: artifact_ratio={ar:.3f} > {args.max_artifact_ratio}",
                    file=sys.stderr,
                )
                continue
        else:
            feat_path = session / "features.json"
            if feat_path.is_file():
                feats = json.loads(feat_path.read_text())
            else:
                try:
                    feats = extract_features_from_session(session)
                    write_features_json(session, feats)
                except Exception as exc:
                    print(f"Skip {session.name}: features failed ({exc})", file=sys.stderr)
                    continue

        feature_rows.append(feats)
        sbps.append(float(sbp))
        dbps.append(float(dbp))
        used_sessions.append(session.name)

    if len(feature_rows) < args.min_sessions:
        print(
            f"Only {len(feature_rows)} usable sessions; need >= {args.min_sessions}. "
            "Keep collecting.",
            file=sys.stderr,
        )
        return 2

    model = PersonalBPModel(
        args.subject,
        alpha=args.alpha,
        min_sqi=args.min_sqi,
        feature_names=FEATURE_NAMES_V2 if args.features == "v2" else FEATURE_NAMES,
    )
    try:
        report = model.fit(feature_rows, sbps, dbps)
    except ValueError as exc:
        print(f"Train failed: {exc}", file=sys.stderr)
        return 2

    out = model_path(args.subject, models_root)
    model.save(out)

    print("--- Personal BP model ---")
    print(f"Subject:   {args.subject}")
    print(f"Sessions:  {report.n_used}/{report.n_samples} used (SQI>={args.min_sqi})")
    print(f"SBP MAE:   {report.sbp_mae:.2f} mmHg  (train, optimistic)")
    print(f"DBP MAE:   {report.dbp_mae:.2f} mmHg  (train, optimistic)")
    print(f"Saved:     {out}")
    print("Note: train MAE overfits; collect a held-out set before trusting numbers.")
    print("Research prototype only — not a medical device.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
