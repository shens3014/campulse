#!/usr/bin/env python3
"""Write a local HTML review of fusion and cuff sessions. No upload, no video."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a local HTML session review.")
    p.add_argument("--subject", default="self")
    p.add_argument("--html", type=Path, default=Path("outputs/review.html"))
    p.add_argument("--force", action="store_true", help="Overwrite an existing HTML file")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    from bp.paths import model_path
    from bp.paths import subject_dir as bp_subject
    from fusion.paths import subject_dir as fusion_subject
    from fusion.review import load_review, render_html

    out = args.html
    if out.exists() and not args.force:
        print(f"{out} 已存在。若要覆盖，加上 --force。", file=sys.stderr)
        return 2
    report = load_review(
        fusion_subject(args.subject),
        bp_subject(args.subject),
        model_file=model_path(args.subject),
    )
    tz_name = datetime.now().astimezone().tzname() or "local"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(report, subject=args.subject, tz_name=tz_name), encoding="utf-8")
    print(
        f"融合 {len(report.fusion)} 段，血压 {len(report.bp)} 段，跳过 {len(report.skipped)} 个目录。"
    )
    print(f"写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
