#!/usr/bin/env python3
"""Estimate SBP/DBP from a face video using a personal calibrated model."""

from __future__ import annotations

import argparse
import json
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bp.features import extract_features_from_bvp
from bp.model import PersonalBPModel
from bp.paths import model_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Estimate blood pressure from face video + personal model."
    )
    p.add_argument("video", type=Path, nargs="?", default=None, help="Face video path")
    p.add_argument("--subject", default="self", help="Subject id (default: self)")
    p.add_argument(
        "--model-file",
        type=Path,
        default=None,
        help="Override path to personal model JSON",
    )
    p.add_argument(
        "--rppg-model",
        default="FacePhys.rlap",
        help="open-rppg weights (default: FacePhys.rlap)",
    )
    p.add_argument(
        "--session",
        type=Path,
        default=None,
        help="Use an existing session dir (features.json / rppg_summary) instead of video",
    )
    p.add_argument("--json-out", type=Path, default=None)
    return p.parse_args()


def _to_serializable(value):
    if isinstance(value, dict):
        return {k: _to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except ImportError:
        pass
    return value


def features_from_video(video: Path, rppg_model: str) -> dict:
    import rppg

    model = rppg.Model(rppg_model)
    results = model.process_video(str(video))
    if not results:
        raise RuntimeError("No usable rPPG signal from video")
    hr = results.get("hr")
    sqi = results.get("SQI", results.get("sqi"))
    hrv = results.get("hrv") or {}
    bvp, ts = model.bvp()
    return extract_features_from_bvp(bvp, ts, hr=hr, sqi=sqi, hrv=hrv)


def features_from_session(session: Path, *, v2: bool = False) -> dict:
    feat_path = session / ("features_v2.json" if v2 else "features.json")
    if feat_path.is_file():
        return json.loads(feat_path.read_text())
    if v2:
        raise FileNotFoundError(
            f"Missing {feat_path}. Run scripts/regate_bp_sessions.py --session on this directory."
        )
    from bp.features import extract_features_from_session

    return extract_features_from_session(session)


def gated_features_from_video(video: Path, model_name: str, subject: str) -> dict:
    from scripts.collect_bp_session import process_with_facephys
    from scripts.regate_bp_sessions import process_session
    from eye.config import EyeConfig
    from fusion.config import FusionConfig

    with TemporaryDirectory() as temp:
        session = Path(temp)
        (session / "face.mp4").symlink_to(video)
        process_with_facephys(video, model_name, session)
        options = argparse.Namespace(subject=subject, skip_eye=False, max_artifact_ratio=0.3)
        if process_session(session, options, EyeConfig(), FusionConfig()) != 0:
            raise RuntimeError("Could not extract gated v2 features from video")
        return features_from_session(session, v2=True)


def main() -> int:
    args = parse_args()
    mpath = (
        args.model_file.expanduser().resolve()
        if args.model_file
        else model_path(args.subject)
    )
    if not mpath.is_file():
        print(
            f"Model not found: {mpath}\n"
            f"Train first: python scripts/train_bp_model.py --subject {args.subject}",
            file=sys.stderr,
        )
        return 1

    bp_model = PersonalBPModel.load(mpath)

    v2 = "artifact_ratio" in bp_model.feature_names
    try:
        if args.session is not None:
            feats = features_from_session(args.session.expanduser().resolve(), v2=v2)
            source = str(args.session)
        elif args.video is not None:
            video = args.video.expanduser().resolve()
            if not video.is_file():
                print(f"Video not found: {video}", file=sys.stderr)
                return 1
            print(f"Processing video with {args.rppg_model}…")
            if v2:
                feats = gated_features_from_video(video, args.rppg_model, bp_model.subject_id)
            else:
                feats = features_from_video(video, args.rppg_model)
            source = str(video)
        else:
            print("Provide a video path or --session.", file=sys.stderr)
            return 2
    except Exception as exc:
        print(f"Feature extraction failed: {exc}", file=sys.stderr)
        return 2

    pred = bp_model.predict(feats)
    print("--- BP estimate (personal model) ---")
    print(f"Subject: {bp_model.subject_id}")
    print(f"Source:  {source}")
    print(f"SQI:     {feats.get('sqi')}")
    if not pred["accepted"]:
        print(
            "Signal quality too low — refusing BP estimate. "
            f"Need SQI >= {bp_model.min_sqi}."
        )
        code = 3
    else:
        print(f"SBP:     {pred['sbp']:.0f} mmHg")
        print(f"DBP:     {pred['dbp']:.0f} mmHg")
        code = 0
    print(
        "Research prototype only — not for diagnosis. Recalibrate with a cuff regularly."
    )

    if args.json_out is not None:
        out = args.json_out.expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source": source,
            "subject_id": bp_model.subject_id,
            "model_file": str(mpath),
            "features": feats,
            "prediction": pred,
            "disclaimer": (
                "Research prototype only. Not a medical device."
            ),
        }
        out.write_text(json.dumps(_to_serializable(payload), indent=2))
        print(f"Wrote {out}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
