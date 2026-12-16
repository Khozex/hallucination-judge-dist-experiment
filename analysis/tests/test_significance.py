import numpy as np
import pytest
from sklearn.metrics import f1_score
from statsmodels.stats.contingency_tables import mcnemar

import metrics
from bootstrap import paired_bootstrap
from significance import add_holm, mcnemar_exact


def simulate(rng, accuracy, gold, seeds=3):
    right = rng.random((seeds, gold.size)) < accuracy
    return np.where(right, gold, 1 - gold)


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    gold = rng.integers(0, 2, 300)
    questions = np.repeat(np.arange(60), 5)
    return rng, gold, questions


def test_bootstrap_of_a_judge_against_itself(data):
    rng, gold, questions = data
    verdicts = simulate(rng, 0.8, gold)
    result = paired_bootstrap(gold, questions, verdicts, verdicts, metrics.f1, resamples=500)
    assert result.delta == 0 and result.p_value == 1
    assert result.ci_low <= 0 <= result.ci_high


def test_bootstrap_detects_a_large_difference(data):
    rng, gold, questions = data
    good, bad = simulate(rng, 0.9, gold), simulate(rng, 0.6, gold)
    result = paired_bootstrap(gold, questions, good, bad, metrics.f1, resamples=2000)
    assert result.value_a == pytest.approx(np.mean([f1_score(gold, v) for v in good]))
    assert result.p_value < 0.01 and result.ci_low > 0

    swapped = paired_bootstrap(gold, questions, bad, good, metrics.f1, resamples=2000)
    assert swapped.delta == pytest.approx(-result.delta)


def test_bootstrap_false_positive_rate():
    """With no real difference, about 5% of the tests may reject H0."""
    rejections = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        gold, questions = rng.integers(0, 2, 300), np.repeat(np.arange(60), 5)
        a, b = simulate(rng, 0.75, gold), simulate(rng, 0.75, gold)
        rejections += paired_bootstrap(gold, questions, a, b, metrics.f1, resamples=500, seed=seed).p_value < 0.05
    assert rejections / 200 < 0.10


def test_mcnemar_matches_statsmodels(data):
    rng, gold, _ = data
    (a,), (b,) = simulate(rng, 0.8, gold, seeds=1), simulate(rng, 0.7, gold, seeds=1)
    only_a, only_b, p_value = mcnemar_exact(gold, a, b)
    assert p_value == pytest.approx(mcnemar([[0, only_a], [only_b, 0]], exact=True).pvalue)
    assert mcnemar_exact(gold, a, a) == (0, 0, 1.0)


def test_holm():
    rows = add_holm([{"p_value": p} for p in (0.01, 0.04, 0.03)])
    assert [row["p_holm"] for row in rows] == pytest.approx([0.03, 0.06, 0.06])
    assert [row["reject_h0"] for row in rows] == [True, False, False]
