"""Computes every metric and statistical test from the stored answers and writes results/."""
import csv
from pathlib import Path

import numpy as np

import metrics
from answers import load, teacher_verdicts
from bootstrap import counts, paired_bootstrap
from experiment import CEILING, DISTILLED, FLOOR, RQ1, RQ2, RQ3, RQ4, SEEDS, Comparison, Judge
from report import render
from significance import add_holm, auc_differs_from_chance, mcnemar_exact

RESULTS = Path(__file__).resolve().parent.parent / "results"
TESTED_METRICS = {"f1": metrics.f1, "precision": metrics.precision, "recall": metrics.recall}


def main() -> None:
    questions = (RQ1, RQ2, RQ3)
    results = {
        "descriptive": [describe(judge) for judge in (*DISTILLED, CEILING, FLOOR)],
        "bootstrap": [row for name in TESTED_METRICS for question in questions for row in compare(question, name)],
        "mcnemar": [row for question in questions for row in compare_errors(question)],
        "auc": test_confidence(),
        "agreement": [agreement(judge) for judge in DISTILLED],
    }
    RESULTS.mkdir(exist_ok=True)
    for name, rows in results.items():
        write_csv(RESULTS / f"{name}.csv", rows)
    (RESULTS / "README.md").write_text(render(results))
    print(f"results written to {RESULTS}")


def describe(judge: Judge) -> dict:
    """Mean of each metric over the seeds."""
    answers = load(judge)
    confusion = counts(answers.verdicts, answers.gold)
    return {
        "judge": judge,
        **{name: float(metric(*confusion).mean()) for name, metric in TESTED_METRICS.items()},
        "auc": float(np.mean([metrics.auc(answers.gold, seed) for seed in answers.confidence])),
        "ece": float(np.mean([metrics.ece(answers.gold, seed) for seed in answers.confidence])),
    }


def compare(question: tuple[Comparison, ...], metric: str) -> list[dict]:
    rows = []
    for comparison in question:
        a, b = load(comparison.a), load(comparison.b)
        result = paired_bootstrap(a.gold, a.questions, a.verdicts, b.verdicts, TESTED_METRICS[metric])
        rows.append({"question": comparison.question, "metric": metric, "a": comparison.a, "b": comparison.b, **vars(result)})
    return add_holm(rows)


def compare_errors(question: tuple[Comparison, ...]) -> list[dict]:
    """McNemar seed by seed; the untrained model has a single run, used against every seed."""
    rows = []
    for comparison in question:
        a, b = load(comparison.a), load(comparison.b)
        for seed, verdicts_a, verdicts_b in zip(SEEDS, a.verdicts, np.broadcast_to(b.verdicts, a.verdicts.shape)):
            only_a, only_b, p_value = mcnemar_exact(a.gold, verdicts_a, verdicts_b)
            rows.append({"question": comparison.question, "a": comparison.a, "b": comparison.b, "seed": seed,
                         "only_a_correct": only_a, "only_b_correct": only_b, "p_value": p_value})
    return rows


def test_confidence() -> list[dict]:
    rows = []
    for judge in RQ4:
        answers = load(judge)
        for seed, confidence in zip(SEEDS, answers.confidence, strict=True):
            rows.append({"question": "RQ4", "judge": judge, "seed": seed, "auc": metrics.auc(answers.gold, confidence),
                         "p_value": auc_differs_from_chance(answers.gold, confidence)})
    return add_holm(rows)


def agreement(judge: Judge) -> dict:
    """Exploratory: does the student agree more with its teacher or with the human labels?"""
    answers = load(judge)
    teacher = teacher_verdicts(judge.source)
    return {
        "judge": judge,
        "kappa_teacher": float(np.mean([metrics.kappa(seed, teacher) for seed in answers.verdicts])),
        "kappa_human": float(np.mean([metrics.kappa(seed, answers.gold) for seed in answers.verdicts])),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
