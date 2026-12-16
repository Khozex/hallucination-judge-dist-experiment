"""Checks our metrics against scikit-learn."""
import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support, roc_auc_score

import metrics
from bootstrap import counts


@pytest.mark.parametrize("seed", range(5))
def test_match_scikit_learn(seed):
    rng = np.random.default_rng(seed)
    gold, verdicts = rng.integers(0, 2, (2, 200))
    confidence = rng.random(200).round(1)  # rounding creates ties

    confusion = counts(verdicts[None, :], gold)
    ours = [metric(*confusion).item() for metric in (metrics.precision, metrics.recall, metrics.f1)]
    assert ours == pytest.approx(precision_recall_fscore_support(gold, verdicts, average="binary")[:3])
    assert metrics.auc(gold, confidence) == pytest.approx(roc_auc_score(gold, confidence))
    assert metrics.kappa(gold, verdicts) == pytest.approx(cohen_kappa_score(gold, verdicts))


def test_metrics_are_zero_when_nothing_is_flagged():
    confusion = counts(np.zeros((1, 4), int), np.array([0, 1, 0, 1]))
    assert metrics.precision(*confusion) == metrics.f1(*confusion) == 0


def test_ece():
    gold = np.array([1, 1, 0, 0])
    assert metrics.ece(gold, np.array([1.0, 1.0, 0.0, 0.0])) == 0
    assert metrics.ece(gold, np.array([0.0, 0.0, 1.0, 1.0])) == 1
    assert metrics.ece(gold, np.array([0.8, 0.8, 0.8, 0.8])) == pytest.approx(0.3)
