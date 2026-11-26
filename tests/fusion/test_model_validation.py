import numpy as np
import pytest
from scipy.stats import spearmanr
from fusion.model_validation import spearman, standardize
from fusion.model_fatigue import PersonalFatigueModel
from affect.model import PersonalAffectModel


def test_constant_and_tied_labels():
    assert spearman(np.arange(8), np.ones(8)) is None
    x, y = [1, 1, 2, 3], [3, 2, 2, 1]
    assert spearman(x, y) == pytest.approx(spearmanr(x, y).statistic)


def test_preprocessing_uses_training_only():
    train, test = standardize([[1, np.nan], [3, np.nan]], [[100, 5], [np.nan, np.nan]])
    np.testing.assert_allclose(train, [[-1, 0], [1, 0]])
    np.testing.assert_allclose(test, [[98, 5], [0, 0]])


def test_missing_or_constant_rule_cannot_enable_personal():
    rows = [{'x': float(i)} for i in range(12)]
    labels = [float(i) for i in range(12)]
    for rules in (None, [1.] * 12, [np.nan] * 12):
        model = PersonalFatigueModel(feature_names=['x'])
        report = model.fit(rows, labels, session_ids=[str(i // 2) for i in range(12)],
                           rule_scores=rules, min_samples=3, min_sessions=2,
                           min_kss_unique=2, min_spearman=0)
        assert not report['enabled']
        assert not report['better_than_rule']


def test_constant_affect_labels_do_not_enable():
    model = PersonalAffectModel(feature_names=['x'])
    report = model.fit([{'x': float(i)} for i in range(8)], [1.] * 8, [1.] * 8)
    assert not report['enabled']
    assert report['cv_spearman_v'] is None
