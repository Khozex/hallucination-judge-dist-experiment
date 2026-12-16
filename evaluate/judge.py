"""A student, or the untrained model, loaded to judge responses."""
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MAX_NEW_TOKENS = 1024
VERDICT_KEY = '"is_hallucinated":'


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    generated_tokens: int


class Judge:
    def __init__(self, recipe: dict, adapter: Path | None):
        base = snapshot_download(recipe["base_model"], revision=recipe["base_revision"])
        self.enable_thinking = recipe["enable_thinking"]
        self.tokenizer = AutoTokenizer.from_pretrained(base, padding_side="left")
        self.true_token, self.false_token = (self.single_token(word) for word in ("true", "false"))
        self.end_tokens = [self.tokenizer.convert_tokens_to_ids("<|im_end|>"), self.tokenizer.eos_token_id]

        model = AutoModelForCausalLM.from_pretrained(
            base,
            quantization_config=BitsAndBytesConfig(**recipe["quantization"]),
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
        )
        self.model = (PeftModel.from_pretrained(model, str(adapter)) if adapter else model).eval()

    def single_token(self, word: str) -> int:
        (token,) = self.tokenizer.encode(word, add_special_tokens=False)
        return token

    def render(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_thinking
        )

    @torch.no_grad()
    def generate(self, prompts: list[str]) -> list[Generation]:
        """Decodes greedily."""
        batch = self.tokenize(prompts)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = self.model.generate(
                **batch,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                eos_token_id=self.end_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        generations = []
        for tokens, mask in zip(output[:, batch["input_ids"].shape[1] :], batch["attention_mask"]):
            tokens = tokens[tokens != self.tokenizer.pad_token_id]
            text = self.tokenizer.decode(tokens, skip_special_tokens=True)
            generations.append(Generation(text, int(mask.sum()), len(tokens)))
        return generations

    @torch.no_grad()
    def confidence(self, prompt: str, answer: str) -> float | None:
        """P(true) / (P(true) + P(false)) at the verdict, given the answer up to it."""
        key = answer.find(VERDICT_KEY)
        if key < 0:
            return None
        until_verdict = self.tokenize([prompt + answer[: key + len(VERDICT_KEY)]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.model(input_ids=until_verdict["input_ids"], logits_to_keep=1).logits[0, -1]
        return torch.softmax(logits[[self.true_token, self.false_token]].float(), dim=0)[0].item()

    def tokenize(self, texts: list[str]):
        return self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
