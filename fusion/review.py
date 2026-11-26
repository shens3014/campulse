"""Read-only local session review (docs/session_review_design.md)."""

from __future__ import annotations

import csv
import html
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from fusion.baseline import time_bucket

_STAMP = re.compile(r"(\d{8}T\d{6}Z)")
_STRESS_RANK = {"low": 0, "elevated": 1, "high": 2}
_FATIGUE_RANK = {"normal": 0, "mild": 1, "marked": 2}


@dataclass
class FusionRow:
    path: str
    started_local: str
    bucket: str
    duration_s: float | None
    hr: float | None
    rmssd: float | None
    breathing_rate: float | None
    stress_level: str | None
    fatigue_level: str | None
    notes: list[str] = field(default_factory=list)


@dataclass
class BpRow:
    path: str
    started_local: str
    sbp: float | None
    dbp: float | None
    hr: float | None
    sqi: float | None
    notes: list[str] = field(default_factory=list)


@dataclass
class Skipped:
    path: str
    reason: str


@dataclass
class ReviewReport:
    fusion: list[FusionRow] = field(default_factory=list)
    bp: list[BpRow] = field(default_factory=list)
    skipped: list[Skipped] = field(default_factory=list)
    bucket_notes: dict[str, str] = field(default_factory=dict)
    bucket_hr: dict[str, float | None] = field(default_factory=dict)
    model_mtime: str | None = None
    model_note: str | None = None


def _local_zone(tz: ZoneInfo | None) -> ZoneInfo:
    if tz is not None:
        return tz
    return datetime.now().astimezone().tzinfo  # type: ignore[return-value]


def parse_utc_stamp(name: str) -> datetime | None:
    match = _STAMP.search(name)
    if not match:
        return None
    return datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)


def _parse_iso(text: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _num(text: str | None) -> float | None:
    if text is None or text == "":
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if value != value:
        return None
    return value


def _mode(labels: list[str], rank: dict[str, int]) -> tuple[str | None, bool]:
    counts: dict[str, int] = {}
    for label in labels:
        if label:
            counts[label] = counts.get(label, 0) + 1
    if not counts:
        return None, False
    best = max(counts.values())
    tied = [label for label, count in counts.items() if count == best]
    if len(tied) == 1:
        return tied[0], False
    tied.sort(key=lambda label: rank.get(label, 99))
    return tied[0], True


def _covered_median(rows: list[dict[str, str]], value_key: str) -> tuple[float | None, int]:
    cov_key = f"{value_key}_cov"
    vals: list[float] = []
    for row in rows:
        if cov_key in row:
            cov = _num(row.get(cov_key))
            if cov is None or cov < 0.6:
                continue
        elif value_key not in row:
            return None, 0
        value = _num(row.get(value_key))
        if value is not None:
            vals.append(value)
    if len(vals) < 3:
        return None, len(vals)
    vals.sort()
    mid = len(vals) // 2
    if len(vals) % 2:
        return vals[mid], len(vals)
    return 0.5 * (vals[mid - 1] + vals[mid]), len(vals)


def _fmt_local(dt: datetime, tz: ZoneInfo) -> tuple[str, str]:
    local = dt.astimezone(tz)
    return local.strftime("%Y-%m-%d %H:%M"), time_bucket(local.hour)


def _read_windows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _fusion_row(directory: Path, tz: ZoneInfo) -> FusionRow | None:
    windows_path = directory / "windows.csv"
    if not windows_path.is_file():
        return None
    rows = _read_windows(windows_path)
    started = parse_utc_stamp(directory.name)
    summary_path = directory / "summary.json"
    duration = None
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text())
        except json.JSONDecodeError:
            summary = {}
        if summary.get("duration_s") is not None:
            duration = float(summary["duration_s"])
        if summary.get("started_at"):
            parsed = _parse_iso(str(summary["started_at"]))
            if parsed is not None:
                started = parsed
    if started is None and rows:
        # No absolute stamp: still list the session, bucket unknown.
        started_local, bucket = "未知时间", "global"
    else:
        assert started is not None
        started_local, bucket = _fmt_local(started, tz)
    if duration is None and len(rows) >= 2:
        t0, t1 = _num(rows[0].get("t")), _num(rows[-1].get("t"))
        if t0 is not None and t1 is not None:
            duration = t1 - t0
    notes: list[str] = []
    hr, n_hr = _covered_median(rows, "hr_gated")
    rmssd, n_rmssd = _covered_median(rows, "rmssd")
    rr, _n_rr = _covered_median(rows, "breathing_rate")
    if "hr_gated" in (rows[0] if rows else {}) and n_hr < 3:
        notes.append("有效窗口不足")
        hr = None
    if rows and "rmssd" in rows[0] and n_rmssd < 3:
        rmssd = None
    stress, stress_tie = _mode([row.get("stress_level", "") for row in rows], _STRESS_RANK)
    fatigue, fatigue_tie = _mode([row.get("fatigue_level", "") for row in rows], _FATIGUE_RANK)
    if stress_tie or fatigue_tie:
        notes.append("两档次数相同")
    if (directory / "meta.json").is_file():
        try:
            meta = json.loads((directory / "meta.json").read_text())
        except json.JSONDecodeError:
            meta = {}
        if meta.get("setup_skipped"):
            notes.append("这次开测检查被跳过")
    return FusionRow(
        path=directory.name,
        started_local=started_local,
        bucket=bucket,
        duration_s=duration,
        hr=hr,
        rmssd=rmssd,
        breathing_rate=rr,
        stress_level=stress,
        fatigue_level=fatigue,
        notes=notes,
    )


def _bp_row(directory: Path, tz: ZoneInfo) -> tuple[BpRow | None, Skipped | None]:
    meta_path = directory / "meta.json"
    if not meta_path.is_file():
        return None, Skipped(str(directory), "没有 meta.json")
    try:
        meta = json.loads(meta_path.read_text())
    except json.JSONDecodeError:
        return None, Skipped(str(directory), "meta.json 无法读取")
    cuff = meta.get("cuff")
    if not isinstance(cuff, dict) or cuff.get("sbp") is None or cuff.get("dbp") is None:
        return None, Skipped(str(directory), "缺少袖带读数")
    started = _parse_iso(str(meta.get("created_at", ""))) or parse_utc_stamp(directory.name)
    if started is None:
        started_local = "未知时间"
    else:
        started_local, _bucket = _fmt_local(started, tz)
    rppg = meta.get("rppg") if isinstance(meta.get("rppg"), dict) else {}
    return BpRow(
        path=directory.name,
        started_local=started_local,
        sbp=float(cuff["sbp"]),
        dbp=float(cuff["dbp"]),
        hr=_num(None if rppg.get("hr") is None else str(rppg.get("hr"))),
        sqi=_num(None if rppg.get("SQI") is None else str(rppg.get("SQI"))),
    ), None


def _bucket_summary(rows: list[FusionRow]) -> tuple[dict[str, float | None], dict[str, str]]:
    values: dict[str, float | None] = {}
    notes: dict[str, str] = {}
    for bucket in ("morning", "afternoon", "evening"):
        hrs = [row.hr for row in rows if row.bucket == bucket and row.hr is not None]
        if len(hrs) < 3:
            values[bucket] = None
            notes[bucket] = "样本少"
            continue
        hrs.sort()
        mid = len(hrs) // 2
        values[bucket] = hrs[mid] if len(hrs) % 2 else 0.5 * (hrs[mid - 1] + hrs[mid])
        notes[bucket] = f"{len(hrs)} 次会话"
    return values, notes


def load_review(
    fusion_root: Path | None,
    bp_root: Path | None,
    *,
    model_file: Path | None = None,
    tz: ZoneInfo | None = None,
) -> ReviewReport:
    zone = _local_zone(tz)
    report = ReviewReport()
    if fusion_root is not None and Path(fusion_root).is_dir():
        for directory in sorted(Path(fusion_root).iterdir()):
            if not directory.is_dir() or directory.name.startswith("breath_"):
                continue
            if not (directory / "windows.csv").is_file():
                continue
            row = _fusion_row(directory, zone)
            if row is not None:
                report.fusion.append(row)
    if bp_root is not None and Path(bp_root).is_dir():
        latest: datetime | None = None
        for directory in sorted(Path(bp_root).iterdir()):
            if not directory.is_dir():
                continue
            row, skipped = _bp_row(directory, zone)
            if skipped is not None:
                report.skipped.append(skipped)
            if row is not None:
                report.bp.append(row)
                started = _parse_iso_from_row(directory)
                if started is not None and (latest is None or started > latest):
                    latest = started
        report.model_note, report.model_mtime = _model_note(model_file, latest)
    report.bucket_hr, report.bucket_notes = _bucket_summary(report.fusion)
    return report


def _parse_iso_from_row(directory: Path) -> datetime | None:
    meta_path = directory / "meta.json"
    if not meta_path.is_file():
        return parse_utc_stamp(directory.name)
    try:
        meta = json.loads(meta_path.read_text())
    except json.JSONDecodeError:
        return parse_utc_stamp(directory.name)
    return _parse_iso(str(meta.get("created_at", ""))) or parse_utc_stamp(directory.name)


def _model_note(model_file: Path | None, latest_bp: datetime | None) -> tuple[str | None, str | None]:
    if model_file is None or not Path(model_file).is_file():
        return "还没有血压模型文件。", None
    mtime = datetime.fromtimestamp(Path(model_file).stat().st_mtime, timezone.utc)
    text = mtime.astimezone().strftime("%Y-%m-%d %H:%M")
    if latest_bp is not None and latest_bp - mtime > timedelta(days=14):
        return "模型文件早于最近的袖带记录，若要估计血压需要重新训练。", text
    return None, text


def _cell(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(item)}</th>" for item in headers)
    body = []
    for row in rows:
        body.append("<tr>" + "".join(f"<td>{html.escape(item)}</td>" for item in row) + "</tr>")
    return "<table><thead><tr>" + head + "</tr></thead><tbody>" + "".join(body) + "</tbody></table>"


def render_html(report: ReviewReport, *, subject: str, tz_name: str) -> str:
    fusion_rows = [
        [
            row.started_local,
            row.bucket,
            _cell(row.duration_s, 0),
            _cell(row.hr, 1),
            _cell(row.rmssd, 1),
            _cell(row.breathing_rate, 1),
            row.stress_level or "—",
            row.fatigue_level or "—",
            "；".join(row.notes) if row.notes else "",
        ]
        for row in report.fusion
    ]
    bp_rows = [
        [
            row.started_local,
            _cell(row.sbp, 0),
            _cell(row.dbp, 0),
            _cell(row.hr, 1),
            _cell(row.sqi, 2),
        ]
        for row in report.bp
    ]
    bucket_rows = [
        [name, _cell(report.bucket_hr.get(name), 1), report.bucket_notes.get(name, "")]
        for name in ("morning", "afternoon", "evening")
    ]
    skipped = "".join(
        f"<li>{html.escape(item.path)}：{html.escape(item.reason)}</li>" for item in report.skipped
    )
    empty = ""
    if not report.fusion and not report.bp:
        empty = (
            "<p>还没有可回顾的会话。融合会话来自 "
            "<code>python scripts/fusion_realtime.py</code>，"
            "血压会话来自 <code>python scripts/collect_bp_session.py</code>。</p>"
        )
    model = ""
    if report.model_mtime:
        model += f"<p>血压模型文件修改时间：{html.escape(report.model_mtime)}（本地）。</p>"
    if report.model_note:
        model += f"<p>{html.escape(report.model_note)}</p>"
    fusion_table = (
        _table(
            ["本地时间", "时段", "时长(秒)", "心率中位数", "RMSSD", "呼吸率", "压力", "疲劳", "备注"],
            fusion_rows,
        )
        if fusion_rows
        else "<p>没有融合会话。</p>"
    )
    bp_table = (
        _table(["本地时间", "收缩压", "舒张压", "rPPG 心率", "SQI"], bp_rows)
        if bp_rows
        else "<p>没有袖带会话。</p>"
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>会话回顾 · {html.escape(subject)}</title>
<style>
body {{ font: 15px/1.45 -apple-system, sans-serif; margin: 2rem; color: #222; }}
table {{ border-collapse: collapse; margin: 1rem 0 2rem; }}
th, td {{ border: 1px solid #ccc; padding: 0.35rem 0.6rem; text-align: left; }}
th {{ background: #f4f4f4; }}
.note {{ color: #555; }}
</style>
</head>
<body>
<p class="note">研究原型，个人记录，不能用来判断健康或比较别人。时间按 {html.escape(tz_name)} 显示。</p>
<h1>会话回顾 · {html.escape(subject)}</h1>
{empty}
<h2>融合会话</h2>
{fusion_table}
<h2>早晚心率中位数</h2>
{_table(["时段", "心率", "说明"], bucket_rows)}
<h2>袖带血压</h2>
{model}
{bp_table}
<h2>跳过的目录</h2>
<ul>{skipped or "<li>无</li>"}</ul>
</body>
</html>
"""
