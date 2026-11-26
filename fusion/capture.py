"""Shared webcam capture hub for eye + rPPG consumers."""

from __future__ import annotations

import queue
import threading
import time
from typing import Callable

import numpy as np

from fusion.config import CaptureConfig, FusionConfig


class CaptureHub:
    """One camera reader thread; eye gets latest-frame, rPPG gets drop-oldest queue."""

    def __init__(self, camera: int = 0, config: FusionConfig | CaptureConfig | None = None):
        if isinstance(config, FusionConfig):
            self.config = config.capture
        else:
            self.config = config or CaptureConfig()
        self.camera = int(camera)
        self._cap = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: tuple[np.ndarray, float] | None = None
        self._subscribers: list[queue.Queue] = []
        self._prev_luma: float | None = None
        self._exposure_callbacks: list[Callable[[float, float, float], None]] = []
        self.frames_read = 0
        self.t0: float | None = None

    def on_exposure_jump(self, cb: Callable[[float, float, float], None]) -> None:
        """Register callback(t_abs, prev_luma, new_luma)."""
        self._exposure_callbacks.append(cb)

    def start(self) -> None:
        if self._thread is not None:
            return
        import cv2

        cap = cv2.VideoCapture(self.camera)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera {self.camera}")
        cfg = self.config
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        # Drop warmup frames (AE settle)
        for _ in range(cfg.warmup_drop_frames):
            cap.read()
        self._cap = cap
        self._stop.clear()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "CaptureHub":
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop()

    def subscribe_all_frames(self, maxsize: int | None = None) -> queue.Queue:
        size = self.config.rppg_queue_size if maxsize is None else int(maxsize)
        q: queue.Queue = queue.Queue(maxsize=max(1, size))
        with self._lock:
            self._subscribers.append(q)
        return q

    def latest_for_eye(self) -> tuple[np.ndarray, float] | None:
        """Take the newest RGB frame; discard backlog (returns None if none)."""
        with self._lock:
            item = self._latest
            self._latest = None
        return item

    def _reader(self) -> None:
        import cv2

        assert self._cap is not None
        while not self._stop.is_set():
            ok, bgr = self._cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            t_abs = time.monotonic()
            if self.t0 is None:
                self.t0 = t_abs
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self.frames_read += 1
            self._maybe_exposure(rgb, t_abs)
            with self._lock:
                self._latest = (rgb, t_abs)
                subs = list(self._subscribers)
            for q in subs:
                try:
                    q.put_nowait((rgb, t_abs))
                except queue.Full:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        q.put_nowait((rgb, t_abs))
                    except queue.Full:
                        pass

    def _maybe_exposure(self, rgb: np.ndarray, t_abs: float) -> None:
        # Face-ROI proxy: center crop mean luma (cheap; A1 may refine later)
        h, w = rgb.shape[:2]
        y0, y1 = h // 4, 3 * h // 4
        x0, x1 = w // 4, 3 * w // 4
        crop = rgb[y0:y1, x0:x1]
        luma = float(
            0.299 * crop[:, :, 0].mean()
            + 0.587 * crop[:, :, 1].mean()
            + 0.114 * crop[:, :, 2].mean()
        )
        prev = self._prev_luma
        self._prev_luma = luma
        if prev is None:
            return
        if abs(luma - prev) > self.config.exposure_jump_gray:
            for cb in self._exposure_callbacks:
                try:
                    cb(t_abs, prev, luma)
                except Exception:
                    pass
