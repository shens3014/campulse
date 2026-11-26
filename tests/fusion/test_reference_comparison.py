import numpy as np

from scripts.eval_gating import compare_reference


def test_reference_uses_same_windows_for_both_methods():
    result = compare_reference(
        np.array([100, 74, 76]), np.array([np.nan, 72, 40]), np.array([70, 70, np.nan])
    )
    assert result == {
        "n_common": 1, "mae_raw_common": 4, "mae_gated_common": 2, "mae_reduction_common": 0.5
    }


def test_disjoint_windows_do_not_claim_improvement():
    result = compare_reference(np.array([70, np.nan]), np.array([np.nan, 70]), np.array([70, 70]))
    assert result["n_common"] == 0
    assert result["mae_reduction_common"] is None
