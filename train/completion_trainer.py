"""SFT trainer that computes logits only for the answer.

The loss is the standard one, over the answer tokens. Skipping the logits of the
prompt, which is most of each example, saves GPU memory.
"""
import torch
import torch.nn.functional as F
from trl import SFTTrainer

IGNORED = -100


def answer_logits(model, input_ids, labels, attention_mask=None):
    """Returns the logits that predict the answer, their targets, and the model output."""
    if len(labels) != 1:
        raise ValueError("the trainer expects one example per batch")
    start = int((labels[0] != IGNORED).nonzero()[0])
    needed = labels.shape[1] - start + 1
    output = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=needed, use_cache=False)
    return output.logits[:, :-1], labels[:, start:], output


class CompletionTrainer(SFTTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        logits, targets, output = answer_logits(model, inputs["input_ids"], inputs["labels"], inputs.get("attention_mask"))
        counted = targets != IGNORED
        total = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=IGNORED, reduction="sum")
        loss = total / (counted.sum() if num_items_in_batch is None else num_items_in_batch)

        with torch.no_grad():
            accuracy = ((logits.argmax(-1) == targets) & counted).sum() / counted.sum()
        self._metrics["train" if model.training else "eval"]["mean_token_accuracy"].append(accuracy.item())
        return (loss, output) if return_outputs else loss


def check_loss(model, tokenizer, example: dict, tolerance: float = 1e-3) -> None:
    """Confirms, on one example, that our loss is the model's own loss."""
    prompt = tokenizer(example["prompt"], add_special_tokens=False)["input_ids"]
    answer = tokenizer(example["completion"], add_special_tokens=False)["input_ids"]
    input_ids = torch.tensor([prompt + answer], device=model.device)
    labels = torch.tensor([[IGNORED] * len(prompt) + answer], device=model.device)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        expected = model(input_ids=input_ids, labels=labels).loss.item()
        logits, targets, _ = answer_logits(model, input_ids, labels)
        ours = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten()).item()
    if abs(expected - ours) > tolerance:
        raise RuntimeError(f"the answer-only loss is {ours:.6f}, but the model's loss is {expected:.6f}")


def check_mask(trainer: SFTTrainer, tokenizer, example: dict) -> None:
    """Confirms that the loss covers the whole answer and nothing else."""
    tokenized = trainer.train_dataset[0]
    learned = [token for token, label in zip(tokenized["input_ids"], tokenized["labels"]) if label != IGNORED]
    if learned != tokenizer(example["completion"], add_special_tokens=False)["input_ids"]:
        raise RuntimeError("the loss mask does not match the answer")
