"""AffectTracker: landmarks + eye state → AffectFrame."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from affect.classifier import ExpressionClassifier
from affect.config import AffectConfig
from affect.events import ExpressionEventDetector
from affect.expression import ExpressionAnalyzer
from affect.neutral import NeutralModel
from affect.types import AffectFrame
from eye.filters import OneEuroFilter
from eye.types import FrameEyeState, LandmarkFrame


class AffectTracker:
    def __init__(
        self,
        config: AffectConfig | None = None,
        neutral: NeutralModel | None = None,
        classifier: ExpressionClassifier | None = None,
        *,
        subject_id: str = "self",
    ):
        self.config = config or AffectConfig()
        self.subject_id = subject_id
        self.neutral = neutral or NeutralModel(subject_id, self.config)
        self.analyzer = ExpressionAnalyzer(self.config, self.neutral)
        self.events = ExpressionEventDetector(self.config)
        self.classifier = classifier
        self._frame_idx = 0
        self._t0: float | None = None
        self._frames: list[AffectFrame] = []
        self._valence_filter = OneEuroFilter(
            self.config.one_euro_min_cutoff,
            self.config.one_euro_beta,
            self.config.one_euro_d_cutoff,
        )
        self._last_cls: dict | None = None
        self._last_cls_t: float | None = None
        self._cls_period = 1.0 / max(self.config.classifier_hz, 0.1)

    def reset(self) -> None:
        self.analyzer.reset()
        self.events.reset()
        self._frame_idx = 0
        self._t0 = None
        self._frames.clear()
        self._valence_filter.reset()
        self._last_cls = None
        self._last_cls_t = None
        self.neutral.start_session(0.0)

    def process(
        self,
        lm: LandmarkFrame | None,
        eye: FrameEyeState,
        t: float,
        frame_rgb: np.ndarray | None = None,
    ) -> AffectFrame:
        if self._t0 is None:
            self._t0 = t
            self.neutral.start_session(0.0)
        t_rel = t - self._t0

        if lm is None:
            frame = AffectFrame(
                t=t_rel,
                frame_idx=self._frame_idx,
                valid=False,
                reasons=["no_landmarks"],
            )
            self._frames.append(frame)
            self._frame_idx += 1
            return frame

        au, meta = self.analyzer.analyze(lm, eye, t_rel)
        completed = self.events.update(
            t_rel,
            meta["act_dict"],
            smile_asym=au.smile_asym,
            speech=bool(meta["speech"]),
            upper_ok=bool(meta["upper_ok"]),
            lower_ok=bool(meta["lower_ok"]),
            eye_ok=bool(meta["eye_ok"]),
        )

        cls_out = None
        if (
            self.classifier is not None
            and self.config.classifier_enabled
            and frame_rgb is not None
            and meta["lower_ok"]
            and meta["upper_ok"]
            and lm.face_present
        ):
            due = self._last_cls_t is None or (t_rel - self._last_cls_t) >= self._cls_period
            if due:
                try:
                    cls_out = self.classifier.predict(frame_rgb, lm)
                    self._last_cls = cls_out
                    self._last_cls_t = t_rel
                except Exception:
                    cls_out = None
            elif (
                self._last_cls is not None
                and self._last_cls_t is not None
                and t_rel - self._last_cls_t <= self.config.classifier_hold_s
            ):
                cls_out = self._last_cls

        # Display-smoothed valence (not used for events)
        if meta["expr_valence"] is not None:
            self._valence_filter.filter(float(meta["expr_valence"]), t_rel)
        else:
            self._valence_filter.freeze()

        valid = bool(meta["upper_ok"] or meta["lower_ok"])
        frame = AffectFrame(
            t=t_rel,
            frame_idx=self._frame_idx,
            valid=valid,
            reasons=list(meta["reasons"]),
            au=au,
            expr_valence=meta["expr_valence"],
            expr_valence_upper=meta["expr_valence_upper"],
            facial_activity=meta["facial_activity"],
            proto=meta["proto"],
            cls=cls_out,
            event_completed=completed[-1] if completed else None,
            speech=bool(meta["speech"]),
            yawn=bool(meta["yawn"]),
        )
        # Attach all events this frame for consumers that need them
        frame._events_this_frame = completed  # type: ignore[attr-defined]
        self._frames.append(frame)
        self._frame_idx += 1
        return frame

    def summary(self) -> dict:
        frames = self._frames
        if not frames:
            return {
                "schema": "affect_summary_v1",
                "subject_id": self.subject_id,
                "n_frames": 0,
                "disclaimer": "research prototype, not a medical device",
            }
        valid = [f for f in frames if f.valid]
        smiles = [e for e in self.events.completed if e.kind in ("smile", "duchenne_smile")]
        duration = max(frames[-1].t - frames[0].t, 1e-6)
        return {
            "schema": "affect_summary_v1",
            "subject_id": self.subject_id,
            "duration_s": float(duration),
            "n_frames": len(frames),
            "valid_ratio": len(valid) / max(len(frames), 1),
            "calibrated": self.neutral.calibrated,
            "smile_count": len([e for e in smiles if e.kind == "smile"]),
            "duchenne_count": len([e for e in smiles if e.kind == "duchenne_smile"]),
            "event_counts": _count_events(self.events.completed),
            "disclaimer": "research prototype, not a medical device",
        }


def _count_events(events) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in events:
        out[e.kind] = out.get(e.kind, 0) + 1
    return out
