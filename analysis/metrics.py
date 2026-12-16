"""Metrics of the positive class (hallucinated) and of the judge's confidence.

Precision, recall, and F1 take counts, so the bootstrap can compute them for
thousands of resamples at once.
"""
import numpy as np
from scipy.stats import rankdata


def precision(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    return ratio(tp, tp + fp)


def recall(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    return ratio(tp, tp + fn)


def f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    return ratio(2 * tp, 2 * tp + fp + fn)


def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Zero when there is nothing to divide by."""
    return np.divide(numerator, denominator, out=np.zeros_like(denominator, dtype=float), where=denominator > 0)


def auc(gold: np.ndarray, confidence: np.ndarray) -> float:
    """Probability that a hallucinated response gets more confidence than a faithful one."""
    positives = gold.sum()
    negatives = len(gold) - positives
    rank_sum = rankdata(confidence)[gold == 1].sum()
    return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def ece(gold: np.ndarray, confidence: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    edges = np.arange(1, bins) / bins
    bin_of = np.digitize(confidence, edges)
    gaps = [abs((confidence - gold)[bin_of == b].sum()) for b in range(bins)]
    return float(sum(gaps) / len(gold))


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa between two sets of binary labels."""
    observed = (a == b).mean()
    expected = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((observed - expected) / (1 - expected))
