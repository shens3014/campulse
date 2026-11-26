#!/usr/bin/env python3
"""Evaluate A1 gating vs optional reference HR (§6.7).

Usage:
  python scripts/eval_gating.py --session data/fusion/subjects/self/fusion_<ts> \\
      [--reference ref_hr.csv]

Reference CSV columns: t_unix,hr  (or t,hr). Clock alignment searches ±30 s
cross-correlation offset.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_vendor = ROOT / ".vendor"
if _vendor.is_dir() and str(_vendor) not in sys.path:
    sys.path.insert(0, str(_vendor))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate gated vs ungated HR.")
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=None, help="t,hr CSV")
    p.add_argument("--fusion-config", type=Path, default=None)
    p.add_argument("--window-s", type=float, default=10.0)
    p.add_argument("--step-s", type=float, default=1.0)
    p.add_argument(
        "--ablate",
        default=None,
        help="Comma-separated rules to disable (e.g. blink,speech)",
    )
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def _load_ref(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ts, hrs = [], []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = row.get("t_unix") or row.get("t") or row.get("timestamp")
            h = row.get("hr") or row.get("HR")
            if t is None or h is None:
                continue
            try:
                stamp, value = float(t), float(h)
                if np.isfinite(stamp) and np.isfinite(value):
                    ts.append(stamp)
                    hrs.append(value)
            except ValueError:
                continue
    order = np.argsort(ts, kind="stable")
    return np.asarray(ts, dtype=float)[order], np.asarray(hrs, dtype=float)[order]


def _align_offset(est_t: np.ndarray, est_hr: np.ndarray, ref_t: np.ndarray, ref_hr: np.ndarray) -> float:
    """Search ±30 s for max correlation of resampled HR curves."""
    if len(est_t) < 5 or len(ref_t) < 5:
        return 0.0
    # Use session-relative if ref looks absolute: subtract ref start
    grid = np.arange(max(est_t[0], 0), est_t[-1], 1.0)
    if len(grid) < 5:
        return 0.0

    def samp(t, hr, g, off=0.0):
        return np.interp(g, t + off, hr, left=np.nan, right=np.nan)

    best_off, best_c = 0.0, -1.0
    for off in np.linspace(-30.0, 30.0, 61):
        a = samp(est_t, est_hr, grid)
        # Assume ref timestamps are already session-relative OR absolute —
        # try treating as relative to first est sample when ranges differ a lot.
        b = samp(ref_t - ref_t[0] + est_t[0], ref_hr, grid, off)
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 5:
            continue
        aa, bb = a[m] - np.mean(a[m]), b[m] - np.mean(b[m])
        den = np.linalg.norm(aa) * np.linalg.norm(bb)
        if den < 1e-9:
            continue
        c = float(np.dot(aa, bb) / den)
        if c > best_c:
            best_c, best_off = c, float(off)
    return best_off


def compare_reference(raw, gated, reference):
    """Compare both methods on the same windows with valid reference data."""
    common = np.isfinite(raw) & np.isfinite(gated) & np.isfinite(reference)
    result = {"n_common": int(common.sum()), "mae_raw_common": None,
              "mae_gated_common": None, "mae_reduction_common": None}
    if common.any():
        raw_error = float(np.mean(np.abs(raw[common] - reference[common])))
        gated_error = float(np.mean(np.abs(gated[common] - reference[common])))
        result.update(mae_raw_common=raw_error, mae_gated_common=gated_error)
        if raw_error > 1e-6:
            result["mae_reduction_common"] = (raw_error - gated_error) / raw_error
    return result


def main() -> int:
    args = parse_args()
    session = args.session.expanduser().resolve()
    if not session.is_dir():
        print(f"Session not found: {session}", file=sys.stderr)
        return 1

    from fusion.artifacts import artifact_intervals, write_mask_csv
    from fusion.config import FusionConfig
    from fusion.gated_hr import GatedHRTracker, gated_hrv
    from fusion.io import load_bvp_csv, load_eye_frames_csv, write_hr_windows_csv
    from fusion.motion import compute_motion

    fusion_cfg = (
        FusionConfig.load(args.fusion_config) if args.fusion_config else FusionConfig()
    )
    if args.ablate:
        for name in args.ablate.split(","):
            name = name.strip()
            attr = f"enable_{name}"
            if hasattr(fusion_cfg.gating, attr):
                setattr(fusion_cfg.gating, attr, False)
                print(f"Ablate: disabled {attr}")

    eye_csv = session / "eye_frames.csv"
    bvp_csv = session / "bvp.csv"
    if not eye_csv.is_file() or not bvp_csv.is_file():
        print("Need eye_frames.csv and bvp.csv in session.", file=sys.stderr)
        return 1

    eye = load_eye_frames_csv(eye_csv)
    bvp = load_bvp_csv(bvp_csv)
    motion = compute_motion(eye, fusion_cfg)
    report = artifact_intervals(eye, motion, config=fusion_cfg)
    write_mask_csv(session / "mask.csv", report)

    tracker = GatedHRTracker(fusion_cfg)
    rows = []
    if not len(bvp.t) or args.step_s <= 0 or args.window_s <= 0:
        print("Need BVP samples and positive window/step durations.", file=sys.stderr)
        return 2
    t0 = float(bvp.t[0])
    t1 = float(bvp.t[-1])
    ts_grid = np.arange(t0 + args.window_s, t1, args.step_s)
    coverages = []
    for te in ts_grid:
        # slice bvp
        sel = (bvp.t >= te - args.window_s) & (bvp.t < te)
        from fusion.types import BvpSeries

        chunk = BvpSeries(
            t=bvp.t[sel],
            bvp_raw=bvp.bvp_raw[sel],
            bvp_filtered=bvp.bvp_filtered[sel],
        )
        g = tracker.estimate(chunk, report.mask, t_end=float(te), window_s=args.window_s)
        hrv = None
        if abs((te - t0) % 5.0) < args.step_s * 0.6:
            hrv = gated_hrv(chunk, report.mask, fusion_cfg, t_end=float(te))
        rows.append(
            {
                "t": f"{te:.3f}",
                "hr_raw": "" if g.hr_raw is None else f"{g.hr_raw:.3f}",
                "sqi_raw": "" if g.sqi_raw is None else f"{g.sqi_raw:.4f}",
                "hr_gated": "" if g.hr is None else f"{g.hr:.3f}",
                "sqi_gated": "" if g.sqi is None else f"{g.sqi:.4f}",
                "coverage": f"{g.coverage:.4f}",
                "method": g.method,
                "rmssd": "" if hrv is None or hrv.rmssd is None else f"{hrv.rmssd:.3f}",
                "sdnn": "" if hrv is None or hrv.sdnn is None else f"{hrv.sdnn:.3f}",
                "n_clean_ibi": "" if hrv is None else str(hrv.n_clean_ibi),
            }
        )
        coverages.append(g.coverage)

    out_csv = args.out or (session / "hr_windows.csv")
    write_hr_windows_csv(out_csv, rows)

    # Coverage of gated outputs
    gated_hrs = []
    raw_hrs = []
    times = []
    for r in rows:
        times.append(float(r["t"]))
        gated_hrs.append(float(r["hr_gated"]) if r["hr_gated"] != "" else np.nan)
        raw_hrs.append(float(r["hr_raw"]) if r["hr_raw"] != "" else np.nan)
    gated_hrs = np.asarray(gated_hrs)
    raw_hrs = np.asarray(raw_hrs)
    times = np.asarray(times)
    cov_mean = float(np.mean(coverages)) if coverages else 0.0
    gated_avail = float(np.mean(np.isfinite(gated_hrs))) if rows else 0.0
    raw_avail = float(np.mean(np.isfinite(raw_hrs))) if rows else 0.0

    summary = {
        "session": str(session),
        "n_windows": len(rows),
        "mean_coverage": cov_mean,
        "gated_availability": gated_avail,
        "raw_availability": raw_avail,
        "artifact_ratio": report.artifact_ratio(t0, t1),
        "n_mask_intervals": len(report.labeled),
        "rules_enabled": {
            k: getattr(fusion_cfg.gating, k)
            for k in dir(fusion_cfg.gating)
            if k.startswith("enable_")
        },
    }

    if args.reference and not args.reference.is_file():
        print("Reference CSV not found.", file=sys.stderr)
        return 2
    if args.reference:
        ref_t, ref_hr = _load_ref(args.reference)
        if not len(ref_t) or not len(times):
            print("No reference samples or evaluation windows.", file=sys.stderr)
            return 2
        off = _align_offset(times, gated_hrs, ref_t, ref_hr)
        ref_on_grid = np.interp(
            times, ref_t - ref_t[0] + times[0] + off, ref_hr, left=np.nan, right=np.nan
        )
        paired = compare_reference(raw_hrs, gated_hrs, ref_on_grid)
        summary.update(paired)
        m_g = np.isfinite(gated_hrs) & np.isfinite(ref_on_grid)
        m_r = np.isfinite(raw_hrs) & np.isfinite(ref_on_grid)
        mae_g = float(np.mean(np.abs(gated_hrs[m_g] - ref_on_grid[m_g]))) if m_g.any() else None
        mae_r = float(np.mean(np.abs(raw_hrs[m_r] - ref_on_grid[m_r]))) if m_r.any() else None
        summary["reference"] = str(args.reference)
        summary["align_offset_s"] = off
        summary["mae_gated"] = mae_g
        summary["mae_raw"] = mae_r
        summary["mae_reduction"] = paired["mae_reduction_common"]
        print(
            f"MAE raw={mae_r}  gated={mae_g}  "
            f"paired windows={paired['n_common']} paired reduction={paired['mae_reduction_common']}"
        )

    summary_path = session / "gating_eval.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out_csv}")
    print("Research prototype only — not a medical device.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
