"""Expression event detector tests."""

from __future__ import annotations

from affect.config import AffectConfig
from affect.events import ExpressionEventDetector


def _act(**kwargs):
    base = {k: 0.0 for k in (
        "AU1", "AU2", "AU4", "AU5", "AU6", "AU7", "AU9", "AU10",
        "AU12", "AU14", "AU15", "AU17", "AU20", "AU23_24", "AU25_26", "AU28", "AU43",
    )}
    base.update(kwargs)
    return base


def test_standard_smile_one_event():
    det = ExpressionEventDetector(AffectConfig())
    # rise
    for i, s in enumerate([0.1, 0.2, 0.4, 0.5, 0.55, 0.5, 0.4, 0.25, 0.1, 0.05]):
        det.update(
            i * 0.1,
            _act(AU12=s, AU6=0.1),
            smile_asym=0.0,
            speech=False,
            upper_ok=True,
            lower_ok=True,
            eye_ok=True,
        )
    smiles = [e for e in det.completed if e.kind == "smile"]
    assert len(smiles) == 1
    assert smiles[0].peak >= 0.5


def test_threshold_jitter_not_split():
    det = ExpressionEventDetector(AffectConfig(smile_on=0.35, smile_off=0.20))
    # Stay above off_th with small jitter around 0.4
    for i in range(40):
        s = 0.40 + (0.03 if i % 2 == 0 else -0.03)
        det.update(
            i * 0.05,
            _act(AU12=s),
            smile_asym=0.0,
            speech=False,
            upper_ok=True,
            lower_ok=True,
            eye_ok=True,
        )
    # end
    for i in range(40, 50):
        det.update(
            i * 0.05,
            _act(AU12=0.05),
            smile_asym=0.0,
            speech=False,
            upper_ok=True,
            lower_ok=True,
            eye_ok=True,
        )
    smiles = [e for e in det.completed if e.kind == "smile"]
    assert len(smiles) == 1


def test_blink_no_duchenne():
    det = ExpressionEventDetector(AffectConfig())
    # Short AU6+AU12 pulse like a blink (~0.15s) — may start duchenne but AU6 frac fails
    for i, s in enumerate([0.0, 0.4, 0.45, 0.1]):
        done = det.update(
            i * 0.05,
            _act(AU12=s, AU6=s),
            smile_asym=0.0,
            speech=False,
            upper_ok=True,
            lower_ok=True,
            eye_ok=(i not in (1, 2)),  # eye invalid mid-blink
        )
    duchenne = [e for e in det.completed if e.kind == "duchenne_smile"]
    # Either no event or dropped due to AU6 frac / region — should not emit duchenne
    assert len(duchenne) == 0
