"""Loads the stored answers of the judges, aligned by response id."""
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from experiment import CONSENSUS, FLOOR, SEEDS, Judge

DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class Answers:
    """One row per seed and one column per response in `verdicts` and `confidence`."""

    gold: np.ndarray
    questions: np.ndarray
    verdicts: np.ndarray
    confidence: np.ndarray


@cache
def load(judge: Judge) -> Answers:
    if judge == FLOOR:
        paths = [DATA / "answers/untrained.jsonl"]
    else:
        paths = [DATA / f"answers/{judge.source}/{judge.variant}/seed{seed}.jsonl" for seed in SEEDS]
    runs = [read_by_id(path) for path in paths]

    # An answer that is not valid JSON has no verdict: it did not flag the
    # response, so it counts as faithful with zero confidence.
    return Answers(
        gold=np.array([record["gold_label"] for record in runs[0]]),
        questions=np.array([record["source_id"] for record in runs[0]]),
        verdicts=np.array([[record["student_label"] or 0 for record in run] for run in runs]),
        confidence=np.array([[record["p_true_token"] or 0.0 for record in run] for run in runs]),
    )


def teacher_verdicts(source: str) -> np.ndarray:
    if source in CONSENSUS:
        votes = sum(teacher_verdicts(teacher) for teacher in CONSENSUS[source])
        return (votes >= 2).astype(int)
    return np.array([record["teacher_label"] for record in read_by_id(DATA / f"annotations/{source}/test.jsonl")])


def read_by_id(path: Path) -> list[dict]:
    with open(path) as file:
        by_id = {record["id"]: record for record in map(json.loads, file)}
    expected = (DATA / "dataset/test_ids.txt").read_text().split()
    if by_id.keys() != set(expected):
        raise ValueError(f"{path}: the ids do not match the test split")
    return [by_id[id] for id in expected]
