"""EyeTracker: orchestrates landmarks → quality → blink/gaze/(pupil/events)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from eye.blink import BlinkDetector, ear_each, mean_ear
from eye.calibration import GazeModel, build_feature_row, screen_xy_to_angle_deg
from eye.config import EyeConfig
from eye.distance import estimate_distance_cm
from eye.events import EventClassifier
from eye.filters import Vec2OneEuro
from eye.gaze import GazeEstimator, iris_rel_both, iris_rel_each
from eye.head_pose import estimate_head_pose
from eye.landmarks import (
    FaceLandmarker,
    canthal_distance_px,
    face_center_norm,
    inter_pupillary_distance,
    mouth_aspect_ratio,
)
from eye.pupil import PupilEstimator
from eye.quality import QualityGate
from eye.summary import build_summary, summary_to_dict
from eye.types import (
    EyeExtras,
    EventState,
    FrameEyeState,
    GazeState,
    HeadPose,
    PupilState,
    SessionSummary,
)


class EyeTracker:
    def __init__(
        self,
        config: EyeConfig | None = None,
        gaze_model: GazeModel | None = None,
        *,
        landmarker: FaceLandmarker | None = None,
        subject_id: str = "self",
        source: str = "unknown",
        retain_history: bool = True,
    ):
        self.config = config or EyeConfig()
        self.gaze_model = gaze_model
        self.subject_id = subject_id
        self.source = source
        self._owns_landmarker = landmarker is None
        self.landmarker = landmarker or FaceLandmarker(self.config)
        self.quality = QualityGate(self.config)
        self.blink = BlinkDetector(self.config)
        self.gaze = GazeEstimator(self.config)
        self.pupil = PupilEstimator(self.config)
        self.events = EventClassifier(self.config)
        self.iris_filter = Vec2OneEuro(
            self.config.one_euro_min_cutoff,
            self.config.one_euro_beta,
            self.config.one_euro_d_cutoff,
        )
        self.screen_filter = Vec2OneEuro(
            self.config.one_euro_min_cutoff,
            self.config.one_euro_beta,
            self.config.one_euro_d_cutoff,
        )
        self._frames: list[FrameEyeState] | None = [] if retain_history else None
        self._frame_idx = 0
        self._t0: float | None = None
        self._drift_since: float | None = None
        self.pose_drift_alert = False
        self.last_landmarks = None  # LandmarkFrame from most recent process()

    def close(self) -> None:
        if self._owns_landmarker:
            self.landmarker.close()

    def __enter__(self) -> "EyeTracker":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def reset(self) -> None:
        self.quality.reset()
        self.blink.reset()
        self.gaze.reset()
        self.pupil.reset()
        self.events.reset()
        self.iris_filter.reset()
        self.screen_filter.reset()
        if self._frames is not None:
            self._frames.clear()
        self._frame_idx = 0
        self._t0 = None
        self._drift_since = None
        self.pose_drift_alert = False
        self.last_landmarks = None

    def process(self, frame_rgb: np.ndarray, t: float) -> FrameEyeState:
        if self._t0 is None:
            self._t0 = t
        t_rel = t - self._t0
        t_ms = int(max(t_rel, 0.0) * 1000.0)

        lm = self.landmarker.process(frame_rgb, t_ms)
        self.last_landmarks = lm
        pose = estimate_head_pose(lm, self.config) if lm.face_present else HeadPose(
            0.0, 0.0, 0.0, "mediapipe", False
        )
        quality = self.quality.evaluate(frame_rgb, lm, pose)

        ear = mean_ear(lm.points) if lm.face_present else None
        ear_l, ear_r = ear_each(lm.points) if lm.face_present else (None, None)
        raw_iris = iris_rel_both(lm.points) if lm.face_present else None
        iris_l, iris_r = iris_rel_each(lm.points) if lm.face_present else (None, None)

        blink = self.blink.update(
            t=t_rel,
            ear=ear if quality.valid else None,
            pitch=pose.pitch if pose.ok else None,
            iris_rel_y=None if raw_iris is None else raw_iris[1],
            valid=quality.valid,
        )
        if quality.valid and lm.face_present:
            self.blink.update_per_eye(t=t_rel, ear_l=ear_l, ear_r=ear_r, valid=True)
        openness_l, openness_r = self.blink.last_openness_each()

        eyes_closed = blink.phase in ("closed", "closing") or (
            blink.openness is not None and blink.openness < self.config.close_th
        )
        eyes_closed_hint = eyes_closed

        smooth_iris = None
        if quality.valid and raw_iris is not None and not eyes_closed_hint:
            smooth_iris = self.iris_filter.filter(raw_iris, t_rel)
        else:
            self.iris_filter.freeze()

        screen_xy = None
        angle_deg = None
        if (
            self.gaze_model is not None
            and self.gaze_model.is_fitted
            and quality.valid
            and (iris_l is not None or iris_r is not None)
            and pose.ok
            and not eyes_closed
        ):
            use_v1 = self.gaze_model.is_v1
            try:
                feats = build_feature_row(
                    iris_l,
                    iris_r,
                    pose.yaw,
                    pose.pitch,
                    v1_mean=raw_iris,
                    use_v1=use_v1,
                )
                xy = self.gaze_model.predict(feats)
                if smooth_iris is not None:
                    if use_v1:
                        feats_s = build_feature_row(
                            None, None, pose.yaw, pose.pitch, v1_mean=smooth_iris, use_v1=True
                        )
                    else:
                        # Smooth mean applied as cloned eyes for display path
                        feats_s = build_feature_row(
                            smooth_iris, smooth_iris, pose.yaw, pose.pitch, use_v1=False
                        )
                    xy_s = self.gaze_model.predict(feats_s)
                    xy_s = self.screen_filter.filter(xy_s, t_rel)
                    screen_xy = xy_s
                else:
                    screen_xy = xy
                angle_deg = screen_xy_to_angle_deg(
                    xy,
                    self.gaze_model.screen_px,
                    self.gaze_model.distance_cm,
                )
            except Exception:
                screen_xy = None
                angle_deg = None
                self.screen_filter.freeze()

            if self.gaze_model.drift_alert(pose.yaw, pose.pitch, 0.0, self.config):
                if self._drift_since is None:
                    self._drift_since = t_rel
                elif t_rel - self._drift_since >= self.config.pose_drift_hold_s:
                    self.pose_drift_alert = True
            else:
                self._drift_since = None
                self.pose_drift_alert = False
        else:
            self.screen_filter.freeze()

        gaze = self.gaze.update(
            t=t_rel,
            points=lm.points if lm.face_present else None,
            pose=pose,
            eyes_open=not eyes_closed,
            valid=quality.valid,
            screen_xy=screen_xy,
            angle_deg=angle_deg,
            smooth_iris=smooth_iris,
        )
        if raw_iris is not None and gaze.iris_rel is None and quality.valid:
            gaze = GazeState(
                iris_rel=raw_iris,
                direction=gaze.direction,
                screen_xy=gaze.screen_xy,
                angle_deg=gaze.angle_deg,
            )

        pupil = PupilState(ok=False)
        event = EventState()
        if self.config.experimental:
            glare = "glare" in quality.reasons
            ipd = inter_pupillary_distance(lm.points) if lm.face_present else 0.0
            pupil = self.pupil.update(
                t=t_rel,
                frame_rgb=frame_rgb,
                points=lm.points if lm.face_present else np.zeros((0, 3)),
                valid=quality.valid,
                glare=glare,
                ipd=ipd,
                eyes_closed=eyes_closed,
            )
            event = self.events.update(
                t=t_rel,
                angle_deg=angle_deg,
                iris_rel=raw_iris,
                calibrated=self.gaze_model is not None and self.gaze_model.is_fitted,
            )

        canthal = canthal_distance_px(lm.points) if lm.face_present else None
        ipd_px = inter_pupillary_distance(lm.points) if lm.face_present else None
        mar = mouth_aspect_ratio(lm.points) if lm.face_present else None
        fcn = face_center_norm(lm.points, lm.image_size) if lm.face_present else None
        canthal_ref = self.gaze_model.canthal_px_ref if self.gaze_model else None
        dist_calib = self.gaze_model.distance_cm if self.gaze_model else None
        distance = estimate_distance_cm(
            canthal,
            pose.yaw if pose.ok else None,
            canthal_px_ref=canthal_ref,
            distance_calib_cm=dist_calib,
            image_width_px=float(lm.image_size[0]),
            adult_canthal_cm=self.config.adult_canthal_cm,
        )

        extras = EyeExtras(
            openness_l=openness_l if quality.valid else None,
            openness_r=openness_r if quality.valid else None,
            canthal_px=canthal if lm.face_present else None,
            ipd_px=float(ipd_px) if ipd_px else None,
            mar=mar,
            face_center_norm=fcn,
            face_roi_luma=quality.face_roi_luma,
            distance_cm=distance,
        )

        state = FrameEyeState(
            t=t_rel,
            frame_idx=self._frame_idx,
            quality=quality,
            pose=pose,
            blink=blink,
            gaze=gaze,
            pupil=pupil,
            event=event,
            extras=extras,
        )
        if self._frames is not None:
            self._frames.append(state)
        self._frame_idx += 1
        return state

    def summary(self) -> SessionSummary:
        if self._frames is None:
            raise RuntimeError("Session summary requires frame history")
        model_name = None
        calibrated = False
        if self.gaze_model is not None and self.gaze_model.is_fitted:
            calibrated = True
            model_name = f"{self.gaze_model.subject_id}_gaze.json"
        return build_summary(
            frames=self._frames,
            subject_id=self.subject_id,
            source=self.source,
            calibrated=calibrated,
            model_name=model_name,
            experimental=self.config.experimental,
            blink_count=self.blink.blink_count,
            blink_durs=self.blink.blink_durations,
            long_closures=self.blink.long_closure_count,
            pupil_median=self.pupil.session_median() if self.config.experimental else None,
            fixation_count=self.events.fixation_count if self.config.experimental else None,
            saccade_count=self.events.saccade_count if self.config.experimental else None,
        )

    def summary_dict(self) -> dict:
        return summary_to_dict(self.summary())
