"""Self-report labels (KSS / NASA-TLX / task / probes) (§4.6)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fusion.types import TimelineEvent

LabelKind = Literal[
    "kss",
    "nasa_tlx",
    "task_segment",
    "mind_wander",
    "manual",
    "alert",
    "sam",
    "sam_stress",
    "pss",
]


@dataclass
class LabelRecord:
    t: float
    kind: LabelKind
    value: Any
    latency_s: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"t": self.t, "kind": self.kind, "value": self.value}
        if self.latency_s is not None:
            d["latency_s"] = self.latency_s
        if self.detail:
            d["detail"] = self.detail
        return d


class LabelStore:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else None
        self.records: list[LabelRecord] = []
        self._pending_kss_t: float | None = None
        self._pending_sam_t: float | None = None
        self._pending_sam_stress_t: float | None = None

    def attach(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("")

    def add(self, record: LabelRecord) -> TimelineEvent:
        self.records.append(record)
        if self.path is not None:
            with self.path.open("a") as f:
                f.write(json.dumps(record.to_dict()) + "\n")
        return TimelineEvent(
            t=record.t,
            kind="label" if record.kind != "alert" else "alert",
            payload=record.to_dict(),
        )

    def add_kss(self, t: float, value: int, latency_s: float | None = None) -> TimelineEvent:
        if not 1 <= int(value) <= 9:
            raise ValueError("KSS must be 1–9")
        return self.add(LabelRecord(t=t, kind="kss", value=int(value), latency_s=latency_s))

    def add_manual(self, t: float, text: str) -> TimelineEvent:
        return self.add(LabelRecord(t=t, kind="manual", value=text))

    def add_alert(self, t: float, value: str, detail: dict | None = None) -> TimelineEvent:
        return self.add(
            LabelRecord(t=t, kind="alert", value=value, detail=detail or {})
        )

    def add_task(self, t: float, name: str, phase: str = "start") -> TimelineEvent:
        return self.add(
            LabelRecord(t=t, kind="task_segment", value=name, detail={"phase": phase})
        )

    def add_sam(
        self,
        t: float,
        valence: int,
        arousal: int,
        *,
        words: list[str] | None = None,
        latency_s: float | None = None,
    ) -> TimelineEvent:
        if not 1 <= int(valence) <= 9 or not 1 <= int(arousal) <= 9:
            raise ValueError("SAM valence/arousal must be 1–9")
        detail: dict[str, Any] = {"valence": int(valence), "arousal": int(arousal)}
        if words:
            detail["words"] = list(words)
        return self.add(
            LabelRecord(
                t=t,
                kind="sam",
                value={"valence": int(valence), "arousal": int(arousal)},
                latency_s=latency_s,
                detail=detail,
            )
        )

    def maybe_prompt_sam(self, now: float, interval_s: float) -> bool:
        if getattr(self, "_pending_sam_t", None) is not None:
            return True
        last = None
        for r in reversed(self.records):
            if r.kind == "sam":
                last = r.t
                break
        if last is None:
            if now >= interval_s:
                self._pending_sam_t = now
                return True
            return False
        if now - last >= interval_s:
            self._pending_sam_t = now
            return True
        return False

    def resolve_sam(
        self,
        now: float,
        valence: int | None,
        arousal: int | None,
        words: list[str] | None = None,
    ) -> TimelineEvent | None:
        if getattr(self, "_pending_sam_t", None) is None:
            return None
        t0 = self._pending_sam_t
        self._pending_sam_t = None
        if valence is None or arousal is None:
            return None
        return self.add_sam(now, valence, arousal, words=words, latency_s=now - t0)

    def skip_sam_if_timeout(self, now: float, timeout_s: float) -> bool:
        if getattr(self, "_pending_sam_t", None) is None:
            return False
        if now - self._pending_sam_t >= timeout_s:
            self._pending_sam_t = None
            return True
        return False

    def maybe_prompt_kss(self, now: float, interval_s: float) -> bool:
        """Return True if UI should show KSS prompt."""
        if self._pending_kss_t is not None:
            return True
        last = None
        for r in reversed(self.records):
            if r.kind == "kss":
                last = r.t
                break
        if last is None:
            # first prompt after interval from session start ≈ 0
            if now >= interval_s:
                self._pending_kss_t = now
                return True
            return False
        if now - last >= interval_s:
            self._pending_kss_t = now
            return True
        return False

    def resolve_kss(self, now: float, value: int | None) -> TimelineEvent | None:
        if self._pending_kss_t is None:
            return None
        t0 = self._pending_kss_t
        self._pending_kss_t = None
        if value is None:
            return None
        return self.add_kss(now, value, latency_s=now - t0)

    def skip_kss_if_timeout(self, now: float, timeout_s: float) -> bool:
        if self._pending_kss_t is None:
            return False
        if now - self._pending_kss_t >= timeout_s:
            self._pending_kss_t = None
            return True
        return False

    def add_sam_stress(
        self,
        t: float,
        value: int,
        *,
        latency_s: float | None = None,
    ) -> TimelineEvent:
        if not 1 <= int(value) <= 9:
            raise ValueError("SAM-stress must be 1–9")
        return self.add(
            LabelRecord(
                t=t,
                kind="sam_stress",
                value=int(value),
                latency_s=latency_s,
            )
        )

    def add_pss(
        self,
        t: float,
        value: int,
        *,
        items: list[int] | None = None,
        version: str = "pss10_v1",
    ) -> TimelineEvent:
        detail: dict[str, Any] = {"version": version}
        if items is not None:
            detail["items"] = list(items)
        return self.add(
            LabelRecord(t=t, kind="pss", value=int(value), detail=detail)
        )

    def maybe_prompt_sam_stress(self, now: float, interval_s: float) -> bool:
        if self._pending_sam_stress_t is not None:
            return True
        last = None
        for r in reversed(self.records):
            if r.kind == "sam_stress":
                last = r.t
                break
        if last is None:
            if now >= interval_s:
                self._pending_sam_stress_t = now
                return True
            return False
        if now - last >= interval_s:
            self._pending_sam_stress_t = now
            return True
        return False

    def resolve_sam_stress(
        self, now: float, value: int | None
    ) -> TimelineEvent | None:
        if self._pending_sam_stress_t is None:
            return None
        t0 = self._pending_sam_stress_t
        self._pending_sam_stress_t = None
        if value is None:
            return None
        return self.add_sam_stress(now, value, latency_s=now - t0)

    def skip_sam_stress_if_timeout(self, now: float, timeout_s: float) -> bool:
        if self._pending_sam_stress_t is None:
            return False
        if now - self._pending_sam_stress_t >= timeout_s:
            self._pending_sam_stress_t = None
            return True
        return False
