"""Tests other than the bootstrap, and the correction for multiple comparisons."""
import numpy as np
from scipy.stats import binomtest, mannwhitneyu
from statsmodels.stats.multitest import multipletests

ALPHA = 0.05


def mcnemar_exact(gold: np.ndarray, verdicts_a: np.ndarray, verdicts_b: np.ndarray) -> tuple[int, int, float]:
    """Counts the responses that only one judge got right and tests whether they are balanced."""
    a_right, b_right = verdicts_a == gold, verdicts_b == gold
    only_a = int((a_right & ~b_right).sum())
    only_b = int((~a_right & b_right).sum())
    if only_a + only_b == 0:
        return 0, 0, 1.0
    return only_a, only_b, float(binomtest(only_a, only_a + only_b).pvalue)


def auc_differs_from_chance(gold: np.ndarray, confidence: np.ndarray) -> float:
    """P-value of the Mann-Whitney test, equivalent to testing AUC = 0.5."""
    test = mannwhitneyu(confidence[gold == 1], confidence[gold == 0], alternative="two-sided")
    return float(test.pvalue)


def add_holm(rows: list[dict]) -> list[dict]:
    """Adjusts the p-values of one family of tests and adds the decision on H0."""
    reject, adjusted, *_ = multipletests([row["p_value"] for row in rows], alpha=ALPHA, method="holm")
    return [
        {**row, "p_holm": float(p), "reject_h0": bool(decision)}
        for row, p, decision in zip(rows, adjusted, reject, strict=True)
    ]
