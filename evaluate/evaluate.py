"""Runs one judge on the 875 test responses. Responses already in the output file
are skipped, so an interrupted run can be repeated to continue."""
import argparse
import json
import time
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path

from judge import Generation, Judge
from verdict import InvalidAnswer, locate_spans, parse_answer

ROOT = Path(__file__).resolve().parent.parent
BATCH_SIZE = 4


def main() -> None:
    args = parse_args()
    recipe = json.loads((ROOT / "train/recipe.json").read_text())
    if args.source == "untrained":
        name, evalset, variant, adapter = "untrained", "untrained", "full", None
    else:
        name, evalset, variant = f"{args.source}/{args.variant}/seed{args.seed}", args.variant, args.variant
        adapter = args.models / name / "adapter"

    out = args.answers / f"{name}.jsonl"
    done = {row["id"] for row in read(out)} if out.exists() else set()
    pending = [row for row in read(ROOT / f"data/evalsets/{evalset}.jsonl") if row["id"] not in done][: args.limit]
    print(f"{name}: {len(done)} done, {len(pending)} to judge")
    if not pending:
        return

    judge = Judge(recipe, adapter)
    for row in pending:
        row["prompt"] = judge.render(row["messages"])
    pending.sort(key=lambda row: len(row["prompt"]), reverse=True)  # similar lengths need less padding

    out.parent.mkdir(parents=True, exist_ok=True)
    finished = 0
    with open(out, "a", buffering=1) as file:
        for batch in batched(pending, BATCH_SIZE):
            start = time.monotonic()
            generations = judge.generate([row["prompt"] for row in batch])
            seconds = round(time.monotonic() - start, 2)
            for row, generation in zip(batch, generations, strict=True):
                record = build_record(judge, row, generation, variant)
                record["meta"] = {
                    "judge": name,
                    "base_model": recipe["base_model"],
                    "base_revision": recipe["base_revision"],
                    "prompt_tokens": generation.prompt_tokens,
                    "gen_tokens": generation.generated_tokens,
                    "batch_seconds": seconds,
                    "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
            finished += len(batch)
            print(f"{finished}/{len(pending)}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="the student's source of supervision, or 'untrained' for Qwen3-8B itself")
    parser.add_argument("variant", nargs="?", choices=("full", "verdict"))
    parser.add_argument("seed", nargs="?", type=int)
    parser.add_argument("--models", type=Path, default=ROOT / "models", help="directory with the trained students")
    parser.add_argument("--answers", type=Path, default=ROOT / "data/answers", help="output directory")
    parser.add_argument("--limit", type=int, help="judge only the first N responses, for a trial run")
    args = parser.parse_args()
    if args.source != "untrained" and args.seed is None:
        parser.error("a student needs the variant and the seed")
    return args


def build_record(judge: Judge, row: dict, generation: Generation, variant: str) -> dict:
    record = {
        "id": row["id"],
        "source_id": row["source_id"],
        "task_type": row["task_type"],
        "split": "test",
        "gold_label": row["gold_label"],
    }
    try:
        answer, strict = parse_answer(generation.text, variant)
    except InvalidAnswer as error:
        return record | {
            "valid_json": False,
            "strict_json": False,
            "student_label": None,
            "student": None,
            "p_true_token": None,
            "consistent": None,
            "spans_not_found": 0,
            "error": str(error),
            "raw": generation.text,
        }
    spans_not_found = locate_spans(answer, row["response"])
    return record | {
        "valid_json": True,
        "strict_json": strict,
        "student_label": int(answer["is_hallucinated"]),
        "student": answer,
        "p_true_token": judge.confidence(row["prompt"], generation.text),
        "consistent": answer["is_hallucinated"] == bool(answer["spans"]) if "spans" in answer else None,
        "spans_not_found": spans_not_found,
        "error": None,
        "raw": None,
    }


def read(path: Path) -> list[dict]:
    with open(path) as file:
        return [json.loads(line) for line in file]


if __name__ == "__main__":
    main()
