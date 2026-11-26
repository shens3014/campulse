"""Pillow-based Chinese text rendering for OpenCV frames."""

from __future__ import annotations

from pathlib import Path

import numpy as np

_DEFAULT_FONTS = [
    Path("/System/Library/Fonts/PingFang.ttc"),
    Path("/System/Library/Fonts/STHeiti Light.ttc"),
    Path("/Library/Fonts/Arial Unicode.ttf"),
]


def _font(size: int):
    from PIL import ImageFont

    for p in _DEFAULT_FONTS:
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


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
    from PIL import Image, ImageDraw

    rgb = frame_bgr[:, :, ::-1]
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    font = _font(font_size)
    # PIL color is RGB
    fill = (color[2], color[1], color[0])
    draw.text(org, text, font=font, fill=fill, stroke_width=stroke_width)
    out = np.asarray(img)[:, :, ::-1]
    frame_bgr[:] = out
    return frame_bgr
