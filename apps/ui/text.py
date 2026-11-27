"""Pillow-based Chinese text rendering for OpenCV frames."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np

_DEFAULT_FONTS = [
    Path("/System/Library/Fonts/PingFang.ttc"),
    Path("/System/Library/Fonts/STHeiti Light.ttc"),
    Path("/Library/Fonts/Arial Unicode.ttf"),
]


@lru_cache(maxsize=32)
def _font(size: int):
    from PIL import ImageFont

    for p in _DEFAULT_FONTS:
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


@contextmanager
def text_overlay(frame_bgr: np.ndarray):
    """Draw multiple labels with one conversion of the preview frame."""
    from PIL import Image, ImageDraw

    img = Image.fromarray(frame_bgr[:, :, ::-1])
    draw = ImageDraw.Draw(img)

    def put(
        text: str,
        org: tuple[int, int],
        *,
        font_size: int = 22,
        color: tuple[int, int, int] = (220, 220, 220),
        stroke_width: int = 0,
    ) -> None:
        fill = (color[2], color[1], color[0])
        draw.text(org, text, font=_font(font_size), fill=fill, stroke_width=stroke_width)

    yield put
    frame_bgr[:] = np.asarray(img)[:, :, ::-1]


def draw_text(
    frame_bgr: np.ndarray,
    text: str,
    org: tuple[int, int],
    *,
    font_size: int = 22,
    color: tuple[int, int, int] = (220, 220, 220),
    stroke_width: int = 0,
) -> np.ndarray:
    """Draw UTF-8 text onto a BGR numpy image; returns same array (in-place)."""
    with text_overlay(frame_bgr) as put:
        put(text, org, font_size=font_size, color=color, stroke_width=stroke_width)
    return frame_bgr
