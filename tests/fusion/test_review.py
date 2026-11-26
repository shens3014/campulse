"""A14 session review reads CSV and cuff meta without touching video."""

import json
from zoneinfo import ZoneInfo

from fusion.review import load_review


TZ = ZoneInfo("Asia/Shanghai")


def _write_windows(directory, rows, fieldnames):
    import csv

    directory.mkdir(parents=True)
    with (directory / "windows.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_median_ignores_low_coverage(tmp_path):
    fusion = tmp_path / "fusion"
    rows = []
    for i in range(8):
        rows.append(
            {
                "t": str(i * 5),
                "hr_gated": "40" if i < 4 else "80",
                "hr_gated_cov": "0.2" if i < 4 else "0.9",
            }
        )
    _write_windows(
        fusion / "fusion_20261113T020000Z",
        rows,
        ["t", "hr_gated", "hr_gated_cov"],
    )
    report = load_review(fusion, None, tz=TZ)
    assert len(report.fusion) == 1
    assert report.fusion[0].hr == 80
    assert report.fusion[0].bucket == "morning"
    assert report.fusion[0].stress_level is None


def test_utc_noon_is_evening_in_shanghai(tmp_path):
    fusion = tmp_path / "fusion"
    rows = [{"t": str(i), "hr_gated": "70", "hr_gated_cov": "1"} for i in range(3)]
    _write_windows(fusion / "fusion_20261113T120000Z", rows, ["t", "hr_gated", "hr_gated_cov"])
    report = load_review(fusion, None, tz=TZ)
    assert report.fusion[0].bucket == "evening"


def test_empty_subject(tmp_path):
    report = load_review(tmp_path / "missing", tmp_path / "also_missing", tz=TZ)
    assert report.fusion == []
    assert report.bp == []


def test_bp_without_cuff_is_skipped(tmp_path):
    bp = tmp_path / "bp" / "session_20261113T010000Z"
    bp.mkdir(parents=True)
    (bp / "meta.json").write_text(json.dumps({"created_at": "2026-11-13T01:00:00+00:00"}))
    good = tmp_path / "bp" / "session_20261113T020000Z"
    good.mkdir()
    (good / "meta.json").write_text(
        json.dumps(
            {
                "created_at": "2026-11-13T02:00:00+00:00",
                "cuff": {"sbp": 118, "dbp": 76},
                "rppg": {"hr": 72, "SQI": 0.8},
            }
        )
    )
    report = load_review(None, tmp_path / "bp", tz=TZ)
    assert len(report.bp) == 1
    assert report.bp[0].sbp == 118
    assert len(report.skipped) == 1


def test_created_at_overrides_directory_stamp(tmp_path):
    fusion = tmp_path / "fusion" / "fusion_20261113T120000Z"
    rows = [{"t": "0", "hr_gated": "70", "hr_gated_cov": "1"}]
    # three rows so the median is defined
    rows = [{"t": str(i), "hr_gated": "70", "hr_gated_cov": "1"} for i in range(3)]
    _write_windows(fusion, rows, ["t", "hr_gated", "hr_gated_cov"])
    (fusion / "summary.json").write_text(
        json.dumps({"started_at": "2026-11-13T02:00:00+00:00", "duration_s": 40})
    )
    report = load_review(fusion.parent, None, tz=TZ)
    assert report.fusion[0].bucket == "morning"
    assert report.fusion[0].duration_s == 40
