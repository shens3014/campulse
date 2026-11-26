"""Wrapper around rppg.Model for external frame feeding."""

from __future__ import annotations

import queue
import threading
import time
from typing import Any

import numpy as np

from fusion.config import FusionConfig, RppgConfig
from fusion.types import BvpChunk


class RppgStream:
    """Feeds RGB frames into open-rppg and pulls incremental BVP samples."""

    def __init__(
        self,
        model_name: str | None = None,
        config: FusionConfig | RppgConfig | None = None,
        *,
        session_t0: float | None = None,
    ):
        if isinstance(config, FusionConfig):
            self.config = config.rppg
        else:
            self.config = config or RppgConfig()
        if model_name is not None:
            self.config.model_name = model_name
        self.session_t0 = session_t0
        self._model = None
        self._ctx = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._queue: queue.Queue | None = None
        self._rppg_t0_abs: float | None = None
        self._last_pulled_rel: float = -1.0
        self._lock = threading.Lock()
        self.frames_pushed = 0

    def attach_queue(self, q: queue.Queue) -> None:
        self._queue = q

    def start(self, session_t0: float | None = None) -> None:
        if self._model is not None:
            return
        if session_t0 is not None:
            self.session_t0 = session_t0

        import rppg

        model = rppg.Model(self.config.model_name)
        # Limit ORT/BlazeFace threads to reduce contention with MediaPipe (F0 §17.2).
        model.face_detection_threads = max(1, int(self.config.face_detection_threads))
        model.face_resampling_threads = max(1, int(self.config.face_resampling_threads))
        self._model = model
        self._ctx = model.__enter__()
        self._stop.clear()
        if self._queue is not None:
            self._thread = threading.Thread(target=self._consumer, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._model is not None and self._ctx is not None:
            try:
                self._model.__exit__(None, None, None)
            except Exception:
                pass
        self._model = None
        self._ctx = None

    def __enter__(self) -> "RppgStream":
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop()

    def push(self, frame_rgb: np.ndarray, t_abs: float) -> None:
        if self._model is None:
            raise RuntimeError("RppgStream not started")
        if self._rppg_t0_abs is None:
            self._rppg_t0_abs = float(t_abs)
        self._model.update_frame(frame_rgb, float(t_abs))
        self.frames_pushed += 1

    def _consumer(self) -> None:
        assert self._queue is not None
        while not self._stop.is_set():
            try:
                frame, t_abs = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                self.push(frame, t_abs)
            except Exception:
                pass

    def pull_bvp(self, since_t_abs: float | None = None) -> BvpChunk | None:
        """Pull new BVP samples newer than the last pull (session-relative t)."""
        if self._model is None or self._rppg_t0_abs is None:
            return None
        window = -abs(self.config.display_window_s)
        try:
            raw_bvp, ts = self._model.bvp(start=window, raw=True)
            filt_bvp, _ = self._model.bvp(start=window, raw=False)
        except Exception:
            return None
        if len(ts) == 0:
            return None

        # Convert rPPG-relative ts → session-relative t
        # ts is relative to rPPG first frame; rPPG first abs ≈ _rppg_t0_abs
        session_t0 = self.session_t0 if self.session_t0 is not None else self._rppg_t0_abs
        t_sess = np.asarray(ts, dtype=float) + (self._rppg_t0_abs - session_t0)

        if since_t_abs is not None:
            cutoff = since_t_abs - session_t0
        else:
            cutoff = self._last_pulled_rel

        mask = t_sess > cutoff + 1e-6
        if not np.any(mask):
            return None

        t_new = t_sess[mask]
        raw_arr = np.asarray(raw_bvp, dtype=float)
        filt_arr = np.asarray(filt_bvp, dtype=float)
        # Lengths can differ slightly if one call fails filtering; align to min
        n = min(len(t_new), len(raw_arr[mask]) if len(raw_arr) == len(t_sess) else 0)
        if len(raw_arr) != len(t_sess) or len(filt_arr) != len(t_sess):
            # Re-fetch alignment: use index mask on common length
            n_common = min(len(t_sess), len(raw_arr), len(filt_arr))
            t_sess = t_sess[:n_common]
            raw_arr = raw_arr[:n_common]
            filt_arr = filt_arr[:n_common]
            mask = t_sess > cutoff + 1e-6
            if not np.any(mask):
                return None
            t_new = t_sess[mask]
            raw_new = raw_arr[mask]
            filt_new = filt_arr[mask]
        else:
            raw_new = raw_arr[mask]
            filt_new = filt_arr[mask]

        self._last_pulled_rel = float(t_new[-1])
        return BvpChunk(t=t_new, bvp_raw=raw_new, bvp_filtered=filt_new)

    def hr(self, window_s: float | None = None) -> dict[str, Any] | None:
        if self._model is None:
            return None
        start = -abs(window_s if window_s is not None else self.config.display_window_s)
        try:
            return self._model.hr(start=start)
        except Exception:
            return None

    def stats(self) -> dict[str, Any]:
        if self._model is None:
            return {
                "frames": 0,
                "skipped": 0,
                "filled": 0,
                "null": 0,
                "latency": 0.0,
                "frames_pushed": self.frames_pushed,
            }
        st = dict(self._model.statistic)
        st["latency"] = float(self._model.latency)
        st["frames_pushed"] = self.frames_pushed
        frames = max(int(st.get("frames", 0)), 1)
        st["fill_ratio"] = float(st.get("filled", 0)) / frames
        return st

    @property
    def latency(self) -> float:
        if self._model is None:
            return 0.0
        return float(self._model.latency)
