# FacePhys (local)

Local on-device heart-rate estimation from face video using the open-source **FacePhys** weights via [`open-rppg`](https://github.com/KegangWangCCNU/open-rppg).

This is a **research prototype**, not a medical device. Do not use it for diagnosis or clinical decisions.

## Requirements

- macOS (Apple Silicon tested)
- Python **3.9–3.13** (project uses **3.12**; system 3.14 is not supported by `open-rppg`)
- Webcam for realtime mode
- Face clearly visible, stable lighting, minimal large motion

## Setup

```bash
cd /path/to/Facephys
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

# Keep a single OpenCV: open-rppg pulls opencv-python, mediapipe pulls
# opencv-contrib-python, and both write the same cv2/ directory.
pip uninstall -y opencv-python
pip install --force-reinstall --no-deps opencv-contrib-python
```

`requirements.txt` pins `setuptools<81` because current `open-rppg` still imports `pkg_resources`.

The force-reinstall is required: uninstalling `opencv-python` deletes files shared with `opencv-contrib-python`. `pip check` will then report that `open-rppg` wants `opencv-python`; that is expected, since contrib is a superset.

An `objc ... AVFFrameReceiver is implemented in both` warning on `rppg.Model()` comes from `cv2` and PyAV each bundling FFmpeg's `libavdevice`. It is an upstream packaging overlap that cannot be removed without changing `open-rppg`'s dependencies; the smoke check below still loads the model.

Smoke check:

```bash
python -c "import rppg; m=rppg.Model(); print(type(m))"
python -c "import mediapipe as mp; print(mp.__version__)"
```

## Offline video

```bash
source .venv/bin/activate
python scripts/analyze_video.py /path/to/face_video.mp4 \
  --bvp-csv outputs/bvp.csv \
  --json-out outputs/summary.json
```

Use a 20–60s clip with a clear frontal face when possible.

## Realtime webcam

```bash
source .venv/bin/activate
python scripts/realtime_webcam.py --camera 0
```

- Press **q** in the preview window to quit.
- The first several seconds may show `warming up` until enough signal is buffered.
- On macOS, allow Camera access for Terminal or Cursor under **System Settings → Privacy & Security → Camera**.

## Privacy

FacePhys open weights include a privacy addendum: **biometric inference must run on the local device**. These scripts keep video and inference local and do not upload frames.

If you redistribute derived physiological metrics off-device, obtain explicit, informed, revocable consent from the data subject.

## Blood pressure (personal calibration)

Camera-only absolute BP is not reliable. This repo supports a **research** pipeline:

1. Record face video + enter upper-arm cuff labels  
2. Extract BVP features via FacePhys  
3. Fit a **per-subject** ridge model  
4. Estimate SBP/DBP only when signal quality (SQI) is high enough  

**Not a medical device.** Recalibrate with a cuff regularly.

```bash
# 1) Collect one session (~45s face video + cuff readings)
python scripts/collect_bp_session.py --subject self --camera 0

# Repeat across days/conditions until you have ~20–30 sessions, then:
python scripts/train_bp_model.py --subject self

# Estimate from a new video (requires trained model)
python scripts/estimate_bp.py /path/to/face.mp4 --subject self
```

Non-interactive cuff labels (for scripting):

```bash
python scripts/collect_bp_session.py --subject self --sbp 118 120 --dbp 76 74
```

Data lands in `data/bp/subjects/<id>/session_*/` (gitignored). Models in `models/bp/`.

Feature maintenance:

```bash
# Re-extract v1 features (+ optional CSV of features and cuff labels)
python scripts/extract_bp_features.py --subject self --table-out outputs/bp_table.csv

# Re-gate sessions with eye/motion artifact masks → features_v2, then train on v2
python scripts/regate_bp_sessions.py --subject self
python scripts/train_bp_model.py --subject self --features v2
```

## Affect / emotion (A9, experimental)

Local facial AU proxies + valence×arousal state on top of the fusion pipeline. Research prototype only — self-awareness, not diagnosis or monitoring of others. See `docs/affect_design.md`.

```bash
# One-time personal neutral-face calibration (~3 min)
python scripts/affect_calibrate.py --subject self --camera 0

# Realtime fusion panel with affect
python scripts/fusion_realtime.py --camera 0 --subject self --affect

# Offline video
python scripts/analyze_affect_video.py /path/to/face.mp4 --subject self

# Optional: induction protocol (provide your own clips JSON) + train personal model
python scripts/affect_protocol.py --subject self --camera 0 --clips my_clips.json
python scripts/train_affect_model.py --subject self
```

## Eye tracking (blink / coarse gaze)

Local RGB-camera eye module (see `docs/eye_tracking_design.md`). Research prototype only — not a medical device.

```bash
# One-time: Face Landmarker model into models/eye/
mkdir -p models/eye
curl -L -o models/eye/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

# Realtime preview (q to quit)
python scripts/eye_realtime.py --camera 0 --subject self

# Offline video
python scripts/analyze_eye_video.py /path/to/face.mp4 \
  --subject self \
  --csv-out outputs/eye_frames.csv \
  --json-out outputs/eye_summary.json

# Optional 9-point screen gaze calibration (default 3×3 train + 4 validation corners)
python scripts/calibrate_gaze.py --subject self --camera 0 --distance-cm 55
# Denser train grid if needed: --grid 4
```

Do not run eye realtime and rPPG realtime at the same time (they contend for the camera). Pupil / saccade outputs require `--experimental`.

## Eye applications (A3–A8, research)

See `docs/eye_applications_design.md`. A5–A7 need a saved gaze calibration (`calibrate_gaze.py` validation error ≤ 5°); without one they refuse to run or degrade to coarse direction.

```bash
# A3 eye-health assistant (blink rate, distance, 20-20-20 breaks)
python scripts/eye_health.py --camera 0 --subject self --preview

# A4 cognitive-load task protocol (blocks: rest,0back,2back,arith[,video])
python scripts/task_protocol.py --subject self --blocks rest,0back,2back,arith

# A5 gaze heatmap / AOI on a stimulus image
python scripts/gaze_heatmap.py --subject self --image stimulus.png --duration 30

# A6 reading behaviour session
python scripts/reading_session.py --subject self --text article.txt --probes

# A7 gaze interaction demo (dwell click, optional blink confirm)
python scripts/gaze_control_demo.py --subject self --confirm blink

# A8 liveness challenge
python scripts/liveness_check.py --camera 0 --subject self

# Evaluate gated vs ungated HR on a recorded fusion session
python scripts/eval_gating.py --session data/fusion/... --reference ref_hr.csv
```

In `task_protocol.py` the `video` block currently shows a calm placeholder screen; it does not play induction clips yet.

## Stress / respiration / personal fatigue (research)

```bash
# Fusion panel with stress index + RR / pNN50 / LF/HF
python scripts/fusion_realtime.py --camera 0 --subject self --stress

# After collecting KSS labels across sessions:
python scripts/train_fatigue_model.py --subject self
```

Design docs: `docs/stress_design.md`, `docs/respiration_hrv_design.md`, `docs/fatigue_personal_design.md`.  
**Not** supported as products: camera glucose (`docs/glucose_design.md`), SpO₂ (`docs/spo2_design.md`).

What is already specified, what is unfinished, and four additions (recovery, paced breathing, session review, setup check) are indexed in `docs/next_features.md`.

```bash
# S2 stress protocol (order is kept; s skips a block, q ends)
python scripts/stress_protocol.py --subject self --camera 0 --blocks rest,arith_stress,rest

# A15 is on by default for cuff capture; skip it explicitly if needed
python scripts/collect_bp_session.py --subject self --skip-setup

# A15 optional gate before a fusion session
# (rejects extreme dark / overexposure / glare, not only exposure flicker)
python scripts/fusion_realtime.py --camera 0 --subject self --setup --recovery

# A14 local HTML review (no upload)
python scripts/review_sessions.py --subject self --html outputs/review.html

# A13 paced breathing (practice mode; stress/fatigue hidden)
python scripts/breathing_coach.py --subject self --camera 0 --minutes 5
```

## Browser tool (CamPulse)

Client-side webcam dashboard in `web/` — heart rate (POS rPPG), blink, RR/RMSSD, stress/fatigue hints, affect. **No frame upload.** Research prototype only.

- Live: https://shens3014.github.io/campulse/
- Repo: https://github.com/shens3014/campulse

```bash
cd web && python3 -m http.server 8787
# open http://127.0.0.1:8787
```

The browser also shows six visible expression and eye-activity cues, offers guided posture calibration, and keeps session summaries and personal rest baselines locally. See the [browser guide](web/README.md) and [design and validation plan](docs/campulse_state_design.md).

Full FacePhys weights / BP / personal fatigue remain in the Python scripts above.

## Lighting (dark / night / overexposure)

Visible-light rPPG and eye metrics need a usable face ROI. The A15 setup gate (`--setup`, and BP capture by default) fails the window when too many faced frames are **dark**, **bright**, or **glare**, in addition to AE flicker (`exposure`). During measurement, low SQI / invalid quality still withholds readings. See [`docs/setup_coach_design.md`](docs/setup_coach_design.md) §2.1.

Do **not** expect usable heart-rate or fatigue scores in pure darkness; add frontal fill light. Do not auto-tune camera ISP from this repo.

## Notes

- Default model: `FacePhys.rlap`
- Optional upstream browser demo (also local WASM): https://kegangwangccnu.github.io/FacePhys-Demo/
- Paper PDF: `docs/FacePhys2025.pdf`
