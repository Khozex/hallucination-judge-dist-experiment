"""Treatments of the experiment and the comparisons that answer each research question."""
from dataclasses import dataclass

SEEDS = (42, 43, 44)
CONSENSUS = {
    "majority": ("fable", "gemini", "sol"),
    "majority_open": ("gptoss", "muse", "qwen38"),
}
SOURCES = tuple(name for consensus, teachers in CONSENSUS.items() for name in (*teachers, consensus))


@dataclass(frozen=True)
class Judge:
    source: str
    variant: str = ""

    def __str__(self) -> str:
        return f"{self.source}/{self.variant}" if self.variant else self.source


DISTILLED = tuple(Judge(source, variant) for variant in ("full", "verdict") for source in SOURCES)
CEILING = Judge("gold", "verdict")
FLOOR = Judge("untrained")


@dataclass(frozen=True)
class Comparison:
    question: str
    a: Judge
    b: Judge


RQ1 = tuple(
    Comparison("RQ1", Judge(consensus, variant), Judge(teacher, variant))
    for variant in ("full", "verdict")
    for consensus, teachers in CONSENSUS.items()
    for teacher in teachers
)
RQ2 = tuple(Comparison("RQ2", Judge(source, "full"), Judge(source, "verdict")) for source in SOURCES)
RQ3 = tuple(Comparison("RQ3", judge, reference) for reference in (CEILING, FLOOR) for judge in DISTILLED)
RQ4 = (*DISTILLED, CEILING)
