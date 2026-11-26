"""GazeModel ridge fit tests with synthetic linear mapping (v2 per-eye features)."""

from __future__ import annotations

import numpy as np

from eye.calibration import GazeModel, mad_mask
from eye.config import EyeConfig
from eye.gaze import FEATURE_NAMES


def _synth(n_per_point: int = 40, noise: float = 0.01):
    # 9 train (3x3) + 4 val points — matches default calib_grid_n=3
    train_pts = [(x, y) for y in (0.1, 0.5, 0.9) for x in (0.1, 0.5, 0.9)]
    val_pts = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
    rng = np.random.default_rng(0)
    X, y, pids, val_mask = [], [], [], []

    def emit(pid, target, is_val):
        tx, ty = target
        for _ in range(n_per_point):
            ixl = (tx - 0.5) / 0.4 + rng.normal(0, noise)
            iyl = (ty - 0.5) / 0.4 + rng.normal(0, noise)
            ixr = ixl + rng.normal(0, noise * 0.5)
            iyr = iyl + rng.normal(0, noise * 0.5)
            yaw = rng.normal(0, 1)
            pitch = rng.normal(0, 1)
            ixm = 0.5 * (ixl + ixr)
            iym = 0.5 * (iyl + iyr)
            feats = np.array(
                [
                    ixl,
                    iyl,
                    ixr,
                    iyr,
                    yaw,
                    pitch,
                    ixl * ixl,
                    iyl * iyl,
                    ixr * ixr,
                    iyr * iyr,
                    ixl * iyl,
                    ixr * iyr,
                    ixm * yaw,
                    iym * pitch,
                ],
                dtype=float,
            )
            X.append(feats)
            y.append([tx, ty])
            pids.append(pid)
            val_mask.append(is_val)

    for i, pt in enumerate(train_pts):
        emit(i, pt, False)
    for i, pt in enumerate(val_pts):
        emit(100 + i, pt, True)

    return (
        np.asarray(X),
        np.asarray(y),
        np.asarray(pids),
        np.asarray(val_mask, dtype=bool),
    )


def test_fit_low_error():
    X, y, pids, val_mask = _synth()
    assert X.shape[1] == len(FEATURE_NAMES)
    model = GazeModel("test", screen_px=(1920, 1080), distance_cm=55.0)
    report = model.fit(X, y, point_ids=pids, val_mask=val_mask, accept_err_deg=5.0)
    assert report.accepted
    assert report.val_err_deg < 5.0
    assert report.val_err_by_point
    pred = model.predict(X[0])
    assert 0.0 <= pred[0] <= 1.0 and 0.0 <= pred[1] <= 1.0


def test_recenter_shifts_prediction():
    X, y, pids, val_mask = _synth()
    model = GazeModel("test", screen_px=(1920, 1080), distance_cm=55.0)
    model.fit(X, y, point_ids=pids, val_mask=val_mask, accept_err_deg=5.0)
    before = model.predict(X[0], apply_offset=False)
    model.recenter(0.05, -0.03)
    after = model.predict(X[0])
    assert abs(after[0] - np.clip(before[0] + 0.05, 0, 1)) < 1e-6
    assert abs(after[1] - np.clip(before[1] - 0.03, 0, 1)) < 1e-6


def test_default_calib_grid_is_nine_point():
    assert EyeConfig().calib_grid_n == 3
    # Import grid helper without running the script main
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "calibrate_gaze.py"
    spec = importlib.util.spec_from_file_location("calibrate_gaze", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    pts = mod.grid_targets(3, 0.1)
    assert len(pts) == 9
    assert (0.5, 0.5) in pts


def test_mad_mask_rejects_outlier():
    X = np.zeros((20, 3))
    X[10] = [10.0, 10.0, 10.0]
    keep = mad_mask(X, n_mad=3.0)
    assert keep.sum() == 19
    assert not keep[10]


def test_insufficient_samples_rejected():
    X = np.zeros((10, len(FEATURE_NAMES)))
    y = np.zeros((10, 2))
    pids = np.zeros(10, dtype=int)
    val_mask = np.zeros(10, dtype=bool)
    model = GazeModel("test")
    try:
        model.fit(X, y, point_ids=pids, val_mask=val_mask)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_save_load_canthal_and_offset(tmp_path):
    X, y, pids, val_mask = _synth()
    model = GazeModel("test", screen_px=(1920, 1080), distance_cm=55.0, canthal_px_ref=120.0)
    model.fit(X, y, point_ids=pids, val_mask=val_mask, accept_err_deg=5.0)
    model.recenter(0.01, 0.02)
    path = tmp_path / "gaze.json"
    model.save(path)
    loaded = GazeModel.load(path)
    assert loaded.canthal_px_ref == 120.0
    assert abs(loaded.offset_xy[0] - 0.01) < 1e-9
    assert abs(loaded.offset_xy[1] - 0.02) < 1e-9
