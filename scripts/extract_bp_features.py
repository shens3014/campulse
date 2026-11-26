#!/usr/bin/env python3
"""Recompute features.json for BP calibration sessions.

Useful if feature extraction changes after data was collected.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bp.features import extract_features_from_session, write_features_json
from bp.paths import DATA_ROOT, iter_sessions, subject_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract BP features from collected sessions.")
    p.add_argument("--subject", default="self", help="Subject id (default: self)")
    p.add_argument(
        "--session",
        type=Path,
        default=None,
        help="Optional single session directory",
    )
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument(
        "--table-out",
        type=Path,
        default=None,
        help="Optional CSV of all features + cuff labels",
    )
    return p.parse_args()


def load_meta(session: Path) -> dict:
    meta_path = session / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {meta_path}")
    return json.loads(meta_path.read_text())


def main() -> int:
    args = parse_args()
    data_root = args.data_root.expanduser().resolve() if args.data_root else DATA_ROOT

    if args.session is not None:
        sessions = [args.session.expanduser().resolve()]
    else:
        sessions = list(iter_sessions(args.subject, data_root))
        if not sessions:
            print(
                f"No sessions under {subject_dir(args.subject, data_root)}",
                file=sys.stderr,
            )
            return 1

    rows = []
    ok = 0
    for session in sessions:
        try:
            feats = extract_features_from_session(session)
            write_features_json(session, feats)
            meta = load_meta(session)
            cuff = meta.get("cuff") or {}
            row = {
                "session": session.name,
                "sbp": cuff.get("sbp"),
                "dbp": cuff.get("dbp"),
                **feats,
            }
            rows.append(row)
            ok += 1
            print(f"OK  {session.name}  SQI={feats.get('sqi')}  HR={feats.get('hr_fft')}")
        except Exception as exc:
            print(f"FAIL {session}: {exc}", file=sys.stderr)

    if args.table_out is not None and rows:
        import csv

        out = args.table_out.expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys())
        with out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote table: {out}")

    print(f"Done: {ok}/{len(sessions)} sessions")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
