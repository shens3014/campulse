#!/usr/bin/env python3
"""Offline video → AU / expression events / valence-arousal windows.

Research prototype only — not a medical device.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze affect from a face video.")
    p.add_argument("video", type=Path)
    p.add_argument("--subject", default="self")
    p.add_argument("--csv-out", type=Path, default=Path("outputs/affect_frames.csv"))
    p.add_argument("--json-out", type=Path, default=Path("outputs/affect_summary.json"))
    p.add_argument("--events-out", type=Path, default=Path("outputs/affect_events.csv"))
    p.add_argument("--with-rppg", action="store_true", help="Reserved; eye+affect always run")
    p.add_argument("--affect-classifier", type=Path, default=None)
    p.add_argument("--config", type=Path, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not args.video.is_file():
        print(f"Video not found: {args.video}", file=sys.stderr)
        return 1

    import cv2

    from affect.classifier import ExpressionClassifier
    from affect.config import AffectConfig
    from affect.model import PersonalAffectModel
    from affect.neutral import NeutralModel
    from affect.paths import affect_model_path, neutral_model_path
    from affect.summary import (
        write_affect_events_csv,
        write_affect_frames_csv,
        write_affect_summary_json,
    )
    from affect.tracker import AffectTracker
    from affect.types import AffectContext
    from eye.config import EyeConfig
    from eye.paths import landmarker_model_path
    from eye.tracker import EyeTracker
    from fusion.baseline import PersonalBaseline
    from fusion.config import FusionConfig
    from fusion.states.affect import AffectStateModel
    from fusion.timeline import Timeline
    from fusion.windows import WindowFeatureEngine

    if not landmarker_model_path().is_file():
        print(f"Missing landmarker: {landmarker_model_path()}", file=sys.stderr)
        return 1

    eye_cfg = EyeConfig(output_blendshapes=True)
    aff_cfg = AffectConfig.load(args.config) if args.config else AffectConfig()
    neutral = None
    npath = neutral_model_path(args.subject)
    if npath.is_file():
        neutral = NeutralModel.load(npath, aff_cfg)
        print(f"Loaded neutral: {npath}")

    classifier = None
    if args.affect_classifier is not None:
        classifier = ExpressionClassifier(args.affect_classifier)
        aff_cfg.classifier_enabled = True

    personal = None
    apath = affect_model_path(args.subject)
    if apath.is_file():
        personal = PersonalAffectModel.load(apath)
        print(f"Loaded personal affect: {apath} enabled={personal.enabled}")

    if args.with_rppg:
        print("Note: --with-rppg currently records affect only; wire BVP in a later pass.")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        print("Cannot open video", file=sys.stderr)
        return 1

    fusion_cfg = FusionConfig()
    fusion_cfg.affect = aff_cfg
    timeline = Timeline(fusion_cfg)
    win_engine = WindowFeatureEngine(fusion_cfg)
    baseline = PersonalBaseline.load(args.subject, config=fusion_cfg)
    baseline.start_session(0.0)
    state_model = AffectStateModel(fusion_cfg, personal=personal)
    affect = AffectTracker(
        aff_cfg, neutral=neutral, classifier=classifier, subject_id=args.subject
    )
    affect_frames = []
    window_rows = []

    with EyeTracker(eye_cfg, subject_id=args.subject, source=str(args.video)) as eye_tracker:
        frame_i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = float(t_ms) / 1000.0 if t_ms and t_ms > 0 else frame_i / 30.0
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            state = eye_tracker.process(rgb, t)
            timeline.add_eye(state, state.extras)
            afr = affect.process(eye_tracker.last_landmarks, state, t, frame_rgb=rgb)
            timeline.add_affect(afr)
            affect_frames.append(afr)
            feats = win_engine.step(timeline, state.t)
            if feats is not None:
                baseline.observe(feats)
                est = state_model.estimate(
                    feats,
                    baseline,
                    context=AffectContext(face_present=state.quality.valid),
                )
                row = feats.to_flat()
                row["valence_z"] = est.valence_z
                row["arousal_z"] = est.arousal_z
                row["affect_label"] = est.label
                row["affect_conf"] = est.confidence
                row["affect_model"] = est.model
                window_rows.append(row)
            frame_i += 1

    cap.release()
    summary = affect.summary()
    summary["windows"] = len(window_rows)
    if window_rows:
        labels = [r.get("affect_label") for r in window_rows if r.get("affect_label")]
        summary["time_in_label"] = dict(Counter(labels))
        (args.json_out.parent / "affect_windows.json").write_text(
            json.dumps(window_rows[:50], indent=2, default=str)
        ) if False else None

    write_affect_frames_csv(args.csv_out, affect_frames)
    write_affect_events_csv(args.events_out, affect.events.completed)
    write_affect_summary_json(args.json_out, summary)
    print(f"Wrote {args.csv_out}, {args.events_out}, {args.json_out}")
    if summary.get("valid_ratio", 0.0) < 0.2:
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
