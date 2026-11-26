"""Pillow text layout for reading sessions (§11.2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fusion.config import ReadingConfig


_DEFAULT_FONTS = [
    Path("/System/Library/Fonts/PingFang.ttc"),
    Path("/System/Library/Fonts/STHeiti Light.ttc"),
    Path("/Library/Fonts/Arial Unicode.ttf"),
]


@dataclass
class LineBox:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass
class ParagraphBox:
    index: int
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    n_chars: int
    n_lines: int
    lines: list[LineBox] = field(default_factory=list)

    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "text": self.text,
            "x0": self.x0,
            "y0": self.y0,
            "x1": self.x1,
            "y1": self.y1,
            "n_chars": self.n_chars,
            "n_lines": self.n_lines,
        }


@dataclass
class ReadingLayout:
    image_bgr: np.ndarray
    paragraphs: list[ParagraphBox]
    font_size: int
    page_wh: tuple[int, int]
    short_paragraphs: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "font_size": self.font_size,
            "page_wh": list(self.page_wh),
            "short_paragraphs": self.short_paragraphs,
            "paragraphs": [p.to_dict() for p in self.paragraphs],
        }


def _font(size: int):
    from PIL import ImageFont

    for p in _DEFAULT_FONTS:
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def parse_paragraphs(text: str) -> list[str]:
    parts = [p.strip() for p in text.replace("\r\n", "\n").split("\n\n")]
    return [p for p in parts if p]


def _wrap_lines(draw, font, text: str, max_width: float) -> list[str]:
    lines: list[str] = []
    for raw in text.split("\n"):
        if not raw:
            lines.append("")
            continue
        buf = ""
        for ch in raw:
            trial = buf + ch
            bbox = draw.textbbox((0, 0), trial, font=font)
            if bbox[2] - bbox[0] <= max_width or not buf:
                buf = trial
            else:
                lines.append(buf)
                buf = ch
        if buf:
            lines.append(buf)
    return lines


def layout_text(
    text: str,
    page_wh: tuple[int, int],
    *,
    config: ReadingConfig | None = None,
    r_px: float | None = None,
    bg: tuple[int, int, int] = (245, 245, 240),
    fg: tuple[int, int, int] = (20, 20, 20),
) -> ReadingLayout:
    """Render UTF-8 text (blank-line paragraphs) onto a full-page BGR image."""
    from PIL import Image, ImageDraw

    cfg = config or ReadingConfig()
    w, h = int(page_wh[0]), int(page_wh[1])
    font_size = int(cfg.font_size)
    margin = cfg.margin_frac * min(w, h)

    # Optionally bump font if paragraphs would be shorter than 2r
    for _ in range(4):
        font = _font(font_size)
        line_h = font_size * cfg.line_spacing
        para_gap = line_h * cfg.para_spacing_lines
        img = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(img)
        max_w = w - 2 * margin
        y = margin
        paragraphs: list[ParagraphBox] = []
        short: list[int] = []
        paras = parse_paragraphs(text)
        ok_height = True
        for pi, para in enumerate(paras):
            wrapped = _wrap_lines(draw, font, para, max_w)
            if not wrapped:
                continue
            y0 = y
            lines: list[LineBox] = []
            for line in wrapped:
                bbox = draw.textbbox((margin, y), line, font=font)
                draw.text((margin, y), line, font=font, fill=fg)
                lines.append(
                    LineBox(
                        text=line,
                        x0=float(bbox[0]),
                        y0=float(bbox[1]),
                        x1=float(bbox[2]),
                        y1=float(bbox[3]),
                    )
                )
                y += line_h
            y1 = y
            box = ParagraphBox(
                index=pi,
                text=para,
                x0=margin,
                y0=y0,
                x1=w - margin,
                y1=y1,
                n_chars=len(para.replace(" ", "").replace("\n", "")),
                n_lines=len(wrapped),
                lines=lines,
            )
            if r_px is not None and box.height() < 2.0 * r_px:
                short.append(pi)
                ok_height = False
            paragraphs.append(box)
            y += para_gap
            if y > h - margin:
                break
        if ok_height or r_px is None or font_size >= 40:
            bgr = np.asarray(img)[:, :, ::-1].copy()
            return ReadingLayout(
                image_bgr=bgr,
                paragraphs=paragraphs,
                font_size=font_size,
                page_wh=(w, h),
                short_paragraphs=short,
            )
        font_size += 4

    bgr = np.asarray(img)[:, :, ::-1].copy()
    return ReadingLayout(
        image_bgr=bgr,
        paragraphs=paragraphs,
        font_size=font_size,
        page_wh=(w, h),
        short_paragraphs=short,
    )
