from __future__ import annotations

import math
from typing import Callable

import torch


class Generator:
    def __init__(self, model, tokenizer, batch_size: int = 64):
        self.model = model
        self.tok = tokenizer
        self.batch_size = batch_size
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

    def eos_token_ids(self) -> list[int]:
        """Every token id that ends a sequence for this model and tokenizer."""
        ids = {self.tok.eos_token_id}
        configured = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(configured, int):
            ids.add(configured)
        elif configured:
            ids.update(configured)
        return sorted(i for i in ids if i is not None)

    @torch.no_grad()
    def greedy(self, prompts: list[str], max_new_tokens: int, stop: list[str] | None = None,
               logits_processors: Callable[[int], list] | None = None,
               stopping_criteria: Callable[[int], list] | None = None,
               return_token_counts: bool = False):
        """Greedy continuations in input order, each cut at the first stop string.

        logits_processors / stopping_criteria: callables that take the batch's prompt length and
        return lists of Hugging Face processors / criteria for that batch.
        With return_token_counts, also returns the number of generated tokens per prompt.
        """
        from transformers import LogitsProcessorList, StoppingCriteriaList

        stop = stop or []
        was_training = self.model.training
        self.model.eval()
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        outputs: list[str | None] = [None] * len(prompts)
        counts: list[int] = [0] * len(prompts)
        device = next(self.model.parameters()).device
        for start in range(0, len(order), self.batch_size):
            idx = order[start:start + self.batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
            prompt_len = enc["input_ids"].shape[1]
            extra = {}
            if stop:
                extra.update(stop_strings=stop, tokenizer=self.tok)
            if logits_processors:
                extra["logits_processor"] = LogitsProcessorList(logits_processors(prompt_len))
            if stopping_criteria:
                extra["stopping_criteria"] = StoppingCriteriaList(stopping_criteria(prompt_len))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = self.model.generate(
                    **enc, max_new_tokens=max_new_tokens, do_sample=False,
                    temperature=None, top_p=None, top_k=None,
                    pad_token_id=self.tok.pad_token_id, **extra,
                )
            new_tokens = out[:, prompt_len:]
            pad = self.tok.pad_token_id
            for row, (i, text) in enumerate(zip(idx, self.tok.batch_decode(new_tokens, skip_special_tokens=True))):
                outputs[i] = _cut(text, stop)
                counts[i] = int((new_tokens[row] != pad).sum())
        if was_training:
            self.model.train()
        return (outputs, counts) if return_token_counts else outputs


    @torch.no_grad()
    def sample(self, prompts: list[str], n: int, max_new_tokens: int, temperature: float, seed: int,
               stop: list[str] | None = None, return_token_counts: bool = False):
        """n samples per prompt, in input order: plain temperature sampling (top-k off, top-p 1).

        Seeded per batch (derive_seed(seed, batch index)), so a run is reproducible on the same
        hardware and batch size. Returns a list of n continuations per prompt, each cut at the first
        stop string. with return_token_counts, also the generated-token counts in the same shape.
        """
        from .world import derive_seed

        stop = stop or []
        was_training = self.model.training
        self.model.eval()
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        outputs: list[list[str] | None] = [None] * len(prompts)
        counts: list[list[int] | None] = [None] * len(prompts)
        device = next(self.model.parameters()).device
        per_batch = max(1, self.batch_size // n)
        pad = self.tok.pad_token_id
        for b, start in enumerate(range(0, len(order), per_batch)):
            idx = order[start:start + per_batch]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
            prompt_len = enc["input_ids"].shape[1]
            extra = {"stop_strings": stop, "tokenizer": self.tok} if stop else {}
            torch.manual_seed(derive_seed(seed, "sample-batch", b) % (2 ** 63))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = self.model.generate(
                    **enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                    top_k=0, top_p=1.0, num_return_sequences=n, pad_token_id=pad, **extra,
                )
            new_tokens = out[:, prompt_len:]
            texts = self.tok.batch_decode(new_tokens, skip_special_tokens=True)
            for row, i in enumerate(idx):
                rows = range(row * n, (row + 1) * n)
                outputs[i] = [_cut(texts[r], stop) for r in rows]
                counts[i] = [int((new_tokens[r] != pad).sum()) for r in rows]
        if was_training:
            self.model.train()
        return (outputs, counts) if return_token_counts else outputs


def _cut(text: str, stop: list[str]) -> str:
    cut = len(text)
    for s in stop:
        pos = text.find(s)
        if pos != -1:
            cut = min(cut, pos)
    return text[:cut]
