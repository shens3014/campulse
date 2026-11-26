"""AOI dwell / TTFF / visits / transition matrix (§10.4)."""

from __future__ import annotations

from dataclasses import dataclass, field

from apps.aoi.fixations import Fixation
from apps.aoi.grid import AOIRect


@dataclass
class AOIStats:
    aoi_id: str
    dwell_s: float = 0.0
    dwell_ratio: float = 0.0
    ttff_s: float | None = None
    visits: int = 0
    n_fixations: int = 0


@dataclass
class AOIReport:
    stats: list[AOIStats]
    transitions: list[list[int]]  # n×n counts
    unvisited: list[str]
    total_dwell_s: float
    aoi_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "aois": [
                {
                    "id": s.aoi_id,
                    "dwell_s": s.dwell_s,
                    "dwell_ratio": s.dwell_ratio,
                    "ttff_s": s.ttff_s,
                    "visits": s.visits,
                    "n_fixations": s.n_fixations,
                }
                for s in self.stats
            ],
            "transitions": self.transitions,
            "unvisited": self.unvisited,
            "total_dwell_s": self.total_dwell_s,
            "aoi_ids": self.aoi_ids,
        }


def _hit(aois: list[AOIRect], x: float, y: float) -> int | None:
    for i, a in enumerate(aois):
        if a.contains(x, y):
            return i
    return None


def aoi_metrics(
    fixations: list[Fixation],
    aois: list[AOIRect],
    *,
    t0: float = 0.0,
) -> AOIReport:
    n = len(aois)
    ids = [a.id for a in aois]
    dwell = [0.0] * n
    ttff: list[float | None] = [None] * n
    visits = [0] * n
    n_fix = [0] * n
    trans = [[0 for _ in range(n)] for _ in range(n)]
    prev: int | None = None

    for fix in fixations:
        idx = _hit(aois, fix.x, fix.y)
        if idx is None:
            prev = None
            continue
        dwell[idx] += fix.duration_s
        n_fix[idx] += 1
        if ttff[idx] is None:
            ttff[idx] = max(0.0, fix.t_start - t0)
        if prev is None or prev != idx:
            visits[idx] += 1
            if prev is not None:
                trans[prev][idx] += 1
        prev = idx

    total = sum(dwell)
    stats = [
        AOIStats(
            aoi_id=ids[i],
            dwell_s=dwell[i],
            dwell_ratio=(dwell[i] / total) if total > 0 else 0.0,
            ttff_s=ttff[i],
            visits=visits[i],
            n_fixations=n_fix[i],
        )
        for i in range(n)
    ]
    unvisited = [ids[i] for i in range(n) if dwell[i] <= 0]
    return AOIReport(
        stats=stats,
        transitions=trans,
        unvisited=unvisited,
        total_dwell_s=total,
        aoi_ids=ids,
    )
