"""Trains one student with QLoRA. Every student uses the same recipe.json; only the
source of supervision, the variant, and the seed change. An interrupted training
continues from its last checkpoint."""
import argparse
import hashlib
import importlib.metadata
import json
import shutil
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import SFTConfig

from completion_trainer import CompletionTrainer, check_loss, check_mask
from examples import load_examples

ROOT = Path(__file__).resolve().parent.parent
LIBRARIES = ("torch", "transformers", "peft", "trl", "bitsandbytes", "datasets")


def main() -> None:
    args = parse_args()
    recipe = json.loads((ROOT / "train/recipe.json").read_text())
    data = ROOT / "data/trainsets" / args.source / args.variant
    out = args.models / args.source / args.variant / f"seed{args.seed}"
    if (out / "adapter").exists():
        raise SystemExit(f"{out} is already trained")

    base = snapshot_download(recipe["base_model"], revision=recipe["base_revision"])
    tokenizer = AutoTokenizer.from_pretrained(base)
    train, val = (
        load_examples(data / f"{split}.jsonl", tokenizer, recipe["max_length"], recipe["enable_thinking"])
        for split in ("train", "val")
    )

    set_seed(args.seed)  # before the LoRA weights are created
    model = load_model(base, recipe)
    check_loss(model, tokenizer, train[0])

    checkpoints = out / "checkpoints"
    trainer = CompletionTrainer(
        model=model,
        args=training_config(recipe, args, checkpoints),
        train_dataset=train,
        eval_dataset=val,
        processing_class=tokenizer,
    )
    check_mask(trainer, tokenizer, train[0])

    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    result = trainer.train(resume_from_checkpoint=any(checkpoints.glob("checkpoint-*")))
    seconds = round(time.monotonic() - start)
    val_loss = trainer.evaluate()["eval_loss"]

    metadata = {
        "source": args.source,
        "variant": args.variant,
        "seed": args.seed,
        "base_model": recipe["base_model"],
        "base_revision": recipe["base_revision"],
        "train_sha256": sha256(data / "train.jsonl"),
        "val_sha256": sha256(data / "val.jsonl"),
        "train_rows": len(train),
        "val_rows": len(val),
        "gpu": torch.cuda.get_device_name(0),
        "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "train_seconds": seconds,
        "train_loss": result.training_loss,
        "val_loss": val_loss,
        "steps": trainer.state.global_step,
        "versions": {library: importlib.metadata.version(library) for library in LIBRARIES},
    }
    (out / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
    trainer.save_model(str(out / "adapter"))
    shutil.rmtree(checkpoints)
    print(f"{out}: val_loss={val_loss:.4f} in {seconds / 60:.0f} min")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="fable, gemini, sol, majority, gptoss, muse, qwen38, majority_open, or gold")
    parser.add_argument("variant", choices=("full", "verdict"))
    parser.add_argument("seed", type=int, help="the experiment used 42, 43, and 44")
    parser.add_argument("--models", type=Path, default=ROOT / "models", help="output directory")
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early, for a trial run")
    return parser.parse_args()


def load_model(base: str, recipe: dict):
    model = AutoModelForCausalLM.from_pretrained(
        base,
        quantization_config=BitsAndBytesConfig(**recipe["quantization"]),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **recipe["lora"]))


def training_config(recipe: dict, args: argparse.Namespace, checkpoints: Path) -> SFTConfig:
    return SFTConfig(
        **recipe["training"],
        output_dir=str(checkpoints),
        seed=args.seed,
        data_seed=args.seed,
        max_steps=args.max_steps,
        max_length=recipe["max_length"],
        completion_only_loss=True,
        packing=False,
        bf16=True,
        gradient_checkpointing=False,  # already enabled in load_model
        eval_strategy="steps",
        save_strategy="steps",
        report_to="none",
    )


def sha256(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


if __name__ == "__main__":
    main()
