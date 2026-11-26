"""Expression event state machines (§4.7)."""

from __future__ import annotations

from dataclasses import dataclass

from affect.au_map import AU_INDEX, sad_brow_score
from affect.config import AffectConfig
from affect.types import EventKind, ExpressionEvent


@dataclass
class _EvtState:
    kind: EventKind
    phase: str = "idle"  # idle | onset | active
    t_start: float | None = None
    t_apex: float | None = None
    peak: float = 0.0
    asym_at_peak: float | None = None
    speech_frames: int = 0
    total_frames: int = 0
    au6_valid: int = 0
    au6_ok: int = 0
    gap_since: float | None = None


class ExpressionEventDetector:
    def __init__(self, config: AffectConfig | None = None):
        self.cfg = config or AffectConfig()
        self._states: dict[EventKind, _EvtState] = {
            k: _EvtState(kind=k)
            for k in (
                "smile",
                "duchenne_smile",
                "frown",
                "brow_raise",
                "sad_brow",
                "lip_press",
                "nose_wrinkle",
            )
        }
        self.completed: list[ExpressionEvent] = []

    def reset(self) -> None:
        for k in list(self._states):
            self._states[k] = _EvtState(kind=k)
        self.completed.clear()

    def update(
        self,
        t: float,
        act: dict[str, float | None],
        *,
        smile_asym: float | None,
        speech: bool,
        upper_ok: bool,
        lower_ok: bool,
        eye_ok: bool,
    ) -> list[ExpressionEvent]:
        """Advance all event machines; return events completed this frame."""
        cfg = self.cfg
        done: list[ExpressionEvent] = []

        smile = act.get("AU12")
        au6 = act.get("AU6")
        au4 = act.get("AU4")
        au1 = act.get("AU1")
        au2 = act.get("AU2")
        au15 = act.get("AU15")
        au9 = act.get("AU9")
        au10 = act.get("AU10")
        lip = act.get("AU23_24")

        # ---- smile ----
        if lower_ok and smile is not None:
            score = float(smile)
            region_ok = True
        else:
            score = 0.0
            region_ok = False
        ev = self._step(
            "smile",
            t,
            score,
            cfg.smile_on,
            cfg.smile_off,
            cfg.smile_min_s,
            cfg.smile_max_s,
            region_ok=region_ok,
            speech=speech,
            asym=smile_asym,
        )
        if ev:
            ev.subtype = "social"
            done.append(ev)

        # ---- duchenne (subset of smile) ----
        if lower_ok and eye_ok and smile is not None and au6 is not None:
            d_score = float(min(smile, au6))
            d_ok = True
        else:
            d_score = 0.0
            d_ok = False
        st = self._states["duchenne_smile"]
        if d_ok and au6 is not None:
            st.au6_valid += 1
            if au6 >= cfg.duchenne_on:
                st.au6_ok += 1
        ev = self._step(
            "duchenne_smile",
            t,
            d_score,
            cfg.duchenne_on,
            cfg.duchenne_off,
            cfg.smile_min_s,
            cfg.smile_max_s,
            region_ok=d_ok,
            speech=speech,
            asym=smile_asym,
        )
        if ev:
            frac = st.au6_ok / max(st.au6_valid, 1) if st.au6_valid else 0.0
            # Reset counters after emit (state already idle)
            st.au6_ok = 0
            st.au6_valid = 0
            if frac >= cfg.duchenne_au6_frac:
                ev.subtype = "duchenne"
                done.append(ev)
            # else drop (did not meet AU6 persistence)

        # ---- frown ----
        if upper_ok and au4 is not None:
            f_score = float(au4)
            f_ok = True
        else:
            f_score = 0.0
            f_ok = False
        ev = self._step(
            "frown",
            t,
            f_score,
            cfg.frown_on,
            cfg.frown_off,
            cfg.frown_min_s,
            cfg.frown_max_s,
            region_ok=f_ok,
            speech=False,
            asym=None,
        )
        if ev:
            # subtype filled later by state layer with context; store companion AUs in asym unused
            done.append(ev)

        # ---- brow raise ----
        if upper_ok and au1 is not None and au2 is not None:
            b_score = float(min(au1, au2))
            b_ok = True
        else:
            b_score = 0.0
            b_ok = False
        ev = self._step(
            "brow_raise",
            t,
            b_score,
            cfg.brow_raise_on,
            cfg.brow_raise_off,
            cfg.brow_raise_min_s,
            cfg.brow_raise_max_s,
            region_ok=b_ok,
            speech=False,
            asym=None,
        )
        if ev:
            done.append(ev)

        # ---- sad brow ----
        if upper_ok and au1 is not None and au2 is not None and au4 is not None:
            if au4 > cfg.sad_brow_au4_min:
                # build temp act vector-like
                import numpy as np

                vec = np.zeros(len(AU_INDEX))
                vec[AU_INDEX["AU1"]] = au1
                vec[AU_INDEX["AU2"]] = au2
                sb = sad_brow_score(vec)
            else:
                sb = 0.0
            sb_ok = True
        else:
            sb = 0.0
            sb_ok = False
        ev = self._step(
            "sad_brow",
            t,
            float(sb),
            cfg.sad_brow_on,
            cfg.sad_brow_off,
            cfg.sad_brow_min_s,
            cfg.sad_brow_max_s,
            region_ok=sb_ok,
            speech=False,
            asym=None,
        )
        if ev:
            done.append(ev)

        # ---- lip press ----
        if lower_ok and lip is not None:
            lp = float(lip)
            lp_ok = True
        else:
            lp = 0.0
            lp_ok = False
        ev = self._step(
            "lip_press",
            t,
            lp,
            cfg.lip_press_on,
            cfg.lip_press_off,
            cfg.lip_press_min_s,
            cfg.lip_press_max_s,
            region_ok=lp_ok,
            speech=speech,
            asym=None,
        )
        if ev:
            done.append(ev)

        # ---- nose wrinkle ----
        if lower_ok:
            nw = float(max(au9 or 0.0, au10 or 0.0))
            nw_ok = au9 is not None or au10 is not None
        else:
            nw = 0.0
            nw_ok = False
        ev = self._step(
            "nose_wrinkle",
            t,
            nw,
            cfg.nose_wrinkle_on,
            cfg.nose_wrinkle_off,
            cfg.nose_wrinkle_min_s,
            cfg.nose_wrinkle_max_s,
            region_ok=nw_ok,
            speech=speech,
            asym=None,
        )
        if ev:
            done.append(ev)

        for e in done:
            self.completed.append(e)
        return done

    def _step(
        self,
        kind: EventKind,
        t: float,
        score: float,
        on_th: float,
        off_th: float,
        min_s: float,
        max_s: float,
        *,
        region_ok: bool,
        speech: bool,
        asym: float | None,
    ) -> ExpressionEvent | None:
        cfg = self.cfg
        st = self._states[kind]

        if not region_ok:
            if st.phase in ("onset", "active"):
                if st.gap_since is None:
                    st.gap_since = t
                elif t - st.gap_since > cfg.region_gap_hold_s:
                    return self._force_end(st, t, max_s)
            return None
        st.gap_since = None

        if st.phase != "idle":
            st.total_frames += 1
            if speech:
                st.speech_frames += 1

        if st.phase == "idle":
            if score >= on_th:
                st.phase = "onset"
                st.t_start = t
                st.t_apex = t
                st.peak = score
                st.asym_at_peak = asym
                st.speech_frames = 1 if speech else 0
                st.total_frames = 1
            return None

        if st.phase == "onset":
            assert st.t_start is not None
            if score > st.peak:
                st.peak = score
                st.t_apex = t
                st.asym_at_peak = asym
            if score < off_th:
                # aborted
                st.phase = "idle"
                return None
            if t - st.t_start >= min_s:
                st.phase = "active"
            return None

        # active
        assert st.t_start is not None
        if score > st.peak:
            st.peak = score
            st.t_apex = t
            st.asym_at_peak = asym
        sustained = False
        if t - st.t_start >= max_s:
            sustained = True
            return self._emit(st, t, sustained=sustained)
        if score < off_th:
            return self._emit(st, t, sustained=False)
        return None

    def _emit(self, st: _EvtState, t_end: float, *, sustained: bool) -> ExpressionEvent:
        overlap = st.speech_frames / max(st.total_frames, 1)
        ev = ExpressionEvent(
            kind=st.kind,
            t_start=float(st.t_start or t_end),
            t_apex=float(st.t_apex or st.t_start or t_end),
            t_end=float(t_end),
            peak=float(st.peak),
            asym=st.asym_at_peak,
            speech_overlap=float(overlap),
            sustained=sustained,
            low_confidence=overlap > self.cfg.speech_overlap_low_conf,
        )
        kind = st.kind
        self._states[kind] = _EvtState(kind=kind)
        return ev

    def _force_end(self, st: _EvtState, t: float, max_s: float) -> ExpressionEvent | None:
        if st.phase == "idle" or st.t_start is None:
            self._states[st.kind] = _EvtState(kind=st.kind)
            return None
        if t - st.t_start < 0.15:
            self._states[st.kind] = _EvtState(kind=st.kind)
            return None
        return self._emit(st, t, sustained=False)
