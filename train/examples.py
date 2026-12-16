"""Turns a training set into prompt and completion pairs."""
import json
from pathlib import Path

from datasets import Dataset


def load_examples(path: Path, tokenizer, max_length: int, enable_thinking: bool) -> Dataset:
    """Fails instead of truncating when an example does not fit."""
    rows = []
    with open(path) as file:
        for record in map(json.loads, file):
            *conversation, answer = record["messages"]
            prompt = tokenizer.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
            completion = answer["content"] + tokenizer.eos_token
            length = len(tokenizer(prompt + completion, add_special_tokens=False)["input_ids"])
            if length > max_length:
                raise ValueError(f"{path}: id {record['id']} has {length} tokens, above the limit of {max_length}")
            rows.append({"id": record["id"], "prompt": prompt, "completion": completion})
    return Dataset.from_list(rows)
