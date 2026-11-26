"""A6 return-sweep + paragraph HMM unit tests (no camera)."""

from __future__ import annotations

import numpy as np

from apps.reading.layout import ParagraphBox, layout_text, parse_paragraphs
from apps.reading.metrics import reading_metrics
from apps.reading.sweeps import IrisSample, detect_return_sweeps
from apps.reading.tracker import viterbi_path
from fusion.config import ReadingConfig


def test_parse_paragraphs():
    text = "第一段内容。\n\n第二段内容。\n\n\n第三段。"
    paras = parse_paragraphs(text)
    assert len(paras) == 3


def test_layout_produces_boxes():
    text = "这是第一段的文字内容用来测试排版。" * 3 + "\n\n" + "第二段也需要足够多的文字内容。" * 3
    layout = layout_text(text, (800, 600), config=ReadingConfig(font_size=20))
    assert len(layout.paragraphs) >= 2
    assert layout.image_bgr.shape == (600, 800, 3)
    for p in layout.paragraphs:
        assert p.n_lines >= 1
        assert p.y1 > p.y0


def _sawtooth(n_lines: int = 5, fps: float = 30.0, line_s: float = 1.2) -> list[IrisSample]:
    """Synthetic reading: slow +x then fast -x return sweep each line."""
    samples: list[IrisSample] = []
    t = 0.0
    dt = 1.0 / fps
    for _ in range(n_lines):
        # progressive +x over line_s
        n = int(line_s * fps)
        for i in range(n):
            x = -0.15 + 0.35 * (i / max(n - 1, 1))
            samples.append(IrisSample(t=t, iris_rel_x=x, iris_rel_y=0.0, valid=True))
            t += dt
        # return sweep ~0.2 s
        n2 = int(0.2 * fps)
        x0 = samples[-1].iris_rel_x
        for i in range(n2):
            x = x0 - 0.30 * ((i + 1) / n2)
            samples.append(IrisSample(t=t, iris_rel_x=x, iris_rel_y=0.02, valid=True))
            t += dt
    return samples


def test_return_sweeps_sawtooth():
    samples = _sawtooth(5)
    sweeps = detect_return_sweeps(samples, config=ReadingConfig(sweep_init_amp=0.25))
    # 5 lines → up to 5 return sweeps; allow ≥4 (≥80%)
    assert len(sweeps) >= 4


def test_viterbi_recovers_paragraph_sequence():
    paras = [
        ParagraphBox(0, "a", 100, 50, 700, 150, 10, 3),
        ParagraphBox(1, "b", 100, 180, 700, 280, 10, 3),
        ParagraphBox(2, "c", 100, 310, 700, 410, 10, 3),
    ]
    # Spend ~2 s on each paragraph with noise, sequential
    rng = np.random.default_rng(0)
    obs: list[tuple[float, float, float]] = []
    true: list[int] = []
    t = 0.0
    for pi, p in enumerate(paras):
        cy = 0.5 * (p.y0 + p.y1)
        cx = 0.5 * (p.x0 + p.x1)
        for _ in range(20):
            obs.append((t, cx + float(rng.normal(0, 15)), cy + float(rng.normal(0, 20))))
            true.append(pi)
            t += 0.1
    path = viterbi_path(
        obs,
        paras,
        text_x0=100,
        text_x1=700,
        r_px=40.0,
        config=ReadingConfig(),
    )
    # overlap rate
    match = sum(1 for a, b in zip(path, true) if a == b)
    overlap = match / len(true)
    assert overlap >= 0.85


def test_reading_metrics_wpm_and_regressions():
    paras = [
        ParagraphBox(0, "字" * 100, 0, 0, 100, 50, 100, 4),
        ParagraphBox(1, "字" * 80, 0, 60, 100, 110, 80, 3),
    ]
    # path: 0 for 10 steps, then 1 for 10 → completes para 0
    path = [0] * 10 + [1] * 10
    times = [i * 0.5 for i in range(20)]  # 5s each
    from apps.reading.sweeps import ReturnSweep

    sweeps = [ReturnSweep(1.0, 0.2), ReturnSweep(2.0, 0.2), ReturnSweep(3.0, 0.2)]
    # force a regression
    path2 = path + [0] * 2
    times2 = times + [10.0, 10.5]
    rep = reading_metrics(path2, times2, paras, sweeps)
    assert rep.n_regressions >= 1
    assert rep.paragraphs[0].completed
    assert rep.wpm is not None and rep.wpm > 0
