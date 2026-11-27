"""I-DT fixation clustering for region-level AOI analysis (§10.3)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GazeSample:
    t: float
    x: float  # image / screen px
    y: float
    eyes_closed: bool = False


@dataclass
class Fixation:
    t_start: float
    t_end: float
    x: float
    y: float
    n_samples: int

    @property
    def duration_s(self) -> float:
        return max(0.0, self.t_end - self.t_start)


def idt_fixations(
    samples: list[GazeSample],
    *,
    dispersion_px: float,
    min_duration_s: float = 0.2,
) -> list[Fixation]:
    """Dispersion-threshold algorithm; closed-eye samples are skipped without breaking."""
    if not samples or dispersion_px <= 0:
        return []
    open_samples = [s for s in samples if not s.eyes_closed]
    if len(open_samples) < 2:
        return []

    fixations: list[Fixation] = []
    i = 0
    n = len(open_samples)
    while i < n:
        j = i
        xmin = xmax = open_samples[i].x
        ymin = ymax = open_samples[i].y
        while j + 1 < n:
            cand = open_samples[j + 1]
            xlo, xhi = min(xmin, cand.x), max(xmax, cand.x)
            ylo, yhi = min(ymin, cand.y), max(ymax, cand.y)
            if (xhi - xlo) + (yhi - ylo) > dispersion_px:
                break
            xmin, xmax, ymin, ymax = xlo, xhi, ylo, yhi
            j += 1
        t0 = open_samples[i].t
        t1 = open_samples[j].t
        dur = t1 - t0
        if dur >= min_duration_s and j > i:
            segment = open_samples[i : j + 1]
            fixations.append(
                Fixation(
                    t_start=t0,
                    t_end=t1,
                    x=sum(s.x for s in segment) / len(segment),
                    y=sum(s.y for s in segment) / len(segment),
                    n_samples=len(segment),
                )
            )
            i = j + 1
        else:
            i += 1
    return fixations
