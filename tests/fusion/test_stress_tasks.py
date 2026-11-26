"""Stress-protocol helpers: order, arithmetic reset, PSS-10 scoring."""

import pytest

from fusion.stress_tasks import (
    ArithStress,
    block_duration,
    parse_blocks,
    score_pss10,
    speech_phase_split,
    time_in_level,
)


def test_parse_blocks_keeps_order():
    assert parse_blocks("rest,arith_stress,rest") == ["rest", "arith_stress", "rest"]


def test_parse_blocks_rejects_unknown():
    with pytest.raises(ValueError):
        parse_blocks("rest,2back")


def test_block_duration_prep_and_speech_are_not_the_long_block():
    assert block_duration("prep", 180, 120) == 30
    assert block_duration("speech_prep", 180, 120) == 120
    assert block_duration("arith_stress", 180, 120) == 180


def test_speech_split_caps_prepare_at_60s():
    assert speech_phase_split(120) == (60, 60)
    assert speech_phase_split(40) == (20, 20)


def test_arith_wrong_answer_resets_to_start():
    task = ArithStress(start=100, step=13)
    assert task.submit("87") == "ok"
    assert task.value == 87
    assert task.submit("70") == "again"
    assert task.value == 100
    assert task.expect == 87
    assert task.resets == 1


def test_arith_timeout_counts_as_reset():
    task = ArithStress(start=100, step=7)
    assert task.timeout() == "timeout"
    assert task.trials == 1
    assert task.value == 100


def test_pss10_reverse_items():
    assert score_pss10([0] * 10) == 16
    assert score_pss10([4] * 10) == 24
    assert score_pss10([4, 4, 4, 0, 0, 4, 0, 0, 4, 4]) == 40
    with pytest.raises(ValueError):
        score_pss10([0] * 9)


def test_time_in_level_fractions():
    levels = ["low", "low", "high", None]
    assert time_in_level(levels) == {"high": 1 / 3, "low": 2 / 3}
