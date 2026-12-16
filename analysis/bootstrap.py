"""Paired bootstrap of the difference between two judges.

Responses to the same question are not independent, so whole questions are
resampled. Both judges get the same questions, which keeps the test paired. The
training seeds of each judge are resampled too, to include the variation between
trainings. No distribution is assumed for the difference.
"""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

RESAMPLES = 10_000
CONFIDENCE_LEVEL = 0.95

Metric = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class BootstrapResult:
    value_a: float
    value_b: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float


def paired_bootstrap(
    gold: np.ndarray,
    questions: np.ndarray,
    verdicts_a: np.ndarray,
    verdicts_b: np.ndarray,
    metric: Metric,
    resamples: int = RESAMPLES,
    seed: int = 0,
) -> BootstrapResult:
    """`verdicts_a` and `verdicts_b` have one row per training seed."""
    rng = np.random.default_rng(seed)
    value_a = metric(*counts(verdicts_a, gold)).mean()
    value_b = metric(*counts(verdicts_b, gold)).mean()
    delta = value_a - value_b

    weights = draw_questions(questions, resamples, rng)
    resampled_a = resampled_mean(metric, verdicts_a, gold, weights, rng)
    resampled_b = resampled_mean(metric, verdicts_b, gold, weights, rng)
    deltas = resampled_a - resampled_b

    tail = (1 - CONFIDENCE_LEVEL) / 2
    ci_low, ci_high = np.quantile(deltas, [tail, 1 - tail])

    # Two-tailed p-value: centered on zero, as under H0, how often is the
    # resampled difference at least as large as the observed one?
    as_extreme = np.abs(deltas - delta) >= abs(delta)
    p_value = (as_extreme.sum() + 1) / (resamples + 1)
    return BootstrapResult(*map(float, (value_a, value_b, delta, ci_low, ci_high, p_value)))


def draw_questions(questions: np.ndarray, resamples: int, rng: np.random.Generator) -> np.ndarray:
    """How many times each response appears in each resample."""
    _, question_of = np.unique(questions, return_inverse=True)
    return draw(question_of.max() + 1, resamples, rng)[:, question_of]


def draw(size: int, resamples: int, rng: np.random.Generator) -> np.ndarray:
    """How many times each of `size` items is drawn, with replacement, in each resample."""
    return rng.multinomial(size, np.full(size, 1 / size), size=resamples)


def resampled_mean(
    metric: Metric, verdicts: np.ndarray, gold: np.ndarray, weights: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    n_seeds = len(verdicts)
    per_seed = metric(*counts(verdicts, gold, weights))
    return (per_seed * draw(n_seeds, len(weights), rng)).sum(axis=1) / n_seeds


def counts(
    verdicts: np.ndarray, gold: np.ndarray, weights: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """True positives, false positives, and false negatives, per resample and seed."""
    if weights is None:
        weights = np.ones((1, gold.size))
    weights = weights.astype(float)
    flagged, hallucinated = verdicts.astype(bool), gold.astype(bool)
    return (
        weights @ (flagged & hallucinated).T,
        weights @ (flagged & ~hallucinated).T,
        weights @ (~flagged & hallucinated).T,
    )
