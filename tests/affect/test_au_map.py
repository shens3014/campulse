"""AU proxy mapping unit tests."""

from __future__ import annotations

import numpy as np
import pytest

from affect.au_map import (
    AU_INDEX,
    AU_NAMES,
    blendshapes_to_au,
    smile_asymmetry,
)
from eye.landmarks import BLENDSHAPE_INDEX, BLENDSHAPE_NAMES


def _bs(**kwargs) -> np.ndarray:
    v = np.zeros(len(BLENDSHAPE_NAMES), dtype=float)
    for k, val in kwargs.items():
        v[BLENDSHAPE_INDEX[k]] = val
    return v


def test_smile_maps_to_au12():
    bs = _bs(mouthSmileLeft=0.8, mouthSmileRight=0.6)
    r = blendshapes_to_au(bs)
    assert r is not None
    assert r.raw[AU_INDEX["AU12"]] == pytest.approx(0.7)
    assert r.smile_l == pytest.approx(0.8)
    assert smile_asymmetry(r.smile_l, r.smile_r) < 0


def test_missing_name_raises():
    with pytest.raises(KeyError):
        from affect.au_map import _get

        _get(np.zeros(52), "notARealBlendshape")


def test_long_vector_truncated():
    bs = np.concatenate([_bs(mouthSmileLeft=0.8, mouthSmileRight=0.6), [9.0, 9.0]])
    r = blendshapes_to_au(bs)
    assert r is not None
    assert r.raw[AU_INDEX["AU12"]] == pytest.approx(0.7)


def test_short_vector_zero_padded():
    bs = _bs(browInnerUp=0.5)[: BLENDSHAPE_INDEX["browInnerUp"] + 1]
    r = blendshapes_to_au(bs)
    assert r is not None
    assert r.raw[AU_INDEX["AU1"]] == pytest.approx(0.5)
    assert r.raw[AU_INDEX["AU12"]] == 0.0


def test_au_count():
    assert len(AU_NAMES) == 17
    r = blendshapes_to_au(np.zeros(52))
    assert r is not None
    assert r.raw.shape == (17,)
