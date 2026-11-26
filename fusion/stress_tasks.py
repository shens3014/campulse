"""Pure helpers for the stress protocol (docs/stress_design.md §8).

Research labels only. PSS-10 is stored as a session total, not a clinical cutoff.
"""

from __future__ import annotations

STRESS_BLOCKS = frozenset({"rest", "prep", "arith_stress", "speech_prep"})

# Cohen PSS-10. Items 4, 5, 7, 8 (1-based) are reverse scored.
PSS10_PROMPTS = [
    "过去一个月，因意外的事感到心烦",
    "过去一个月，觉得无法掌控重要的事",
    "过去一个月，感到紧张和有压力",
    "过去一个月，有信心处理个人问题",
    "过去一个月，觉得事情顺心",
    "过去一个月，觉得事情多得应付不过来",
    "过去一个月，能控制生活中的恼人事",
    "过去一个月，觉得自己能把事情做好",
    "过去一个月，因无法控制的事而生气",
    "过去一个月，觉得困难多得无法克服",
]
PSS10_REVERSE = frozenset({3, 4, 6, 7})


def parse_blocks(text: str) -> list[str]:
    """Keep the given order. Stress protocols are not shuffled."""
    blocks = [part.strip() for part in text.split(",") if part.strip()]
    unknown = [name for name in blocks if name not in STRESS_BLOCKS]
    if unknown:
        raise ValueError(
            "未知分段: " + ", ".join(unknown) + "。可用 rest, prep, arith_stress, speech_prep"
        )
    if not blocks:
        raise ValueError("至少要有一个分段")
    return blocks


def block_duration(name: str, block_s: float, speech_s: float, prep_s: float = 30.0) -> float:
    if name == "prep":
        return float(prep_s)
    if name == "speech_prep":
        return float(speech_s)
    return float(block_s)


def speech_phase_split(duration_s: float) -> tuple[float, float]:
    """Return (prepare_s, speak_s). Prepare is at most 60 s and at most half."""
    prep = min(60.0, max(0.0, duration_s) / 2.0)
    return prep, max(0.0, duration_s - prep)


def score_pss10(items: list[int]) -> int:
    if len(items) != 10:
        raise ValueError("PSS-10 需要 10 题")
    total = 0
    for index, raw in enumerate(items):
        value = int(raw)
        if not 0 <= value <= 4:
            raise ValueError("每一题必须是 0–4")
        total += (4 - value) if index in PSS10_REVERSE else value
    return total


def time_in_level(levels: list[str | None]) -> dict[str, float]:
    present = [level for level in levels if level]
    if not present:
        return {}
    return {level: present.count(level) / len(present) for level in sorted(set(present))}


class ArithStress:
    """Serial subtraction with reset on a wrong or timed-out answer.

    Feedback stays neutral: the caller shows “不对，从头再来”, never an insult.
    """

    def __init__(self, start: int = 1022, step: int = 13, trial_s: float = 8.0):
        if step <= 0:
            raise ValueError("step must be positive")
        self.start = int(start)
        self.step = int(step)
        self.trial_s = float(trial_s)
        self.value = int(start)
        self.expect = int(start) - int(step)
        self.correct = 0
        self.trials = 0
        self.resets = 0
        self.buf = ""

    def submit(self, text: str) -> str:
        self.trials += 1
        try:
            answer = int(text)
        except ValueError:
            self._reset()
            return "again"
        if answer == self.expect:
            self.correct += 1
            self.value = self.expect
            self.expect = self.value - self.step
            self.buf = ""
            return "ok"
        self._reset()
        return "again"

    def timeout(self) -> str:
        self.trials += 1
        self._reset()
        return "timeout"

    def _reset(self) -> None:
        self.resets += 1
        self.value = self.start
        self.expect = self.start - self.step
        self.buf = ""

    def stats(self) -> dict[str, float | int]:
        return {
            "n_trials": self.trials,
            "correct": self.correct,
            "resets": self.resets,
            "accuracy": self.correct / self.trials if self.trials else 0.0,
            "final_value": self.value,
            "step": self.step,
        }
