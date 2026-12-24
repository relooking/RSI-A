from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

import torch

from .world import derive_seed

PRECISIONS = ("fp32-master-bf16-autocast", "pure-bf16")


@dataclass
class TrainSettings:
    lr: float
    precision: str
    effective_batch: int
    micro_batch: int
    warmup_steps: int
    weight_decay: float
    grad_clip: float
    seed: int
    max_length: int


def encode_records(tokenizer, records, max_length: int) -> list[list[int]]:
    """Each document plus the end-of-sequence token. General text (kind "general") is a window: its
    first max_length tokens, with no end-of-sequence token. Any other document must fit."""
    encoded = []
    for record in records:
        ids = tokenizer(record.text, add_special_tokens=False)["input_ids"]
        if getattr(record, "kind", None) == "general":
            encoded.append(ids[:max_length])
            continue
        ids = ids + [tokenizer.eos_token_id]
        if len(ids) > max_length:
            raise ValueError(f"wake document longer than max_length={max_length}: {record.text!r}")
        encoded.append(ids)
    return encoded


class WakeTrainer:
    def __init__(self, model, tokenizer, records, settings: TrainSettings):
        import bitsandbytes as bnb

        if settings.effective_batch % settings.micro_batch:
            raise ValueError("effective_batch must be a multiple of micro_batch")
        self.model, self.tok, self.s = model, tokenizer, settings
        self.data = encode_records(tokenizer, records, settings.max_length)
        self.optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
        warmup = max(1, settings.warmup_steps)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: min(1.0, (step + 1) / warmup))
        self.step = 0
        self.epoch = 0
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    @property
    def steps_per_epoch(self) -> int:
        return math.ceil(len(self.data) / self.s.effective_batch)

    def _order(self, epoch: int) -> list[int]:
        order = list(range(len(self.data)))
        random.Random(derive_seed(self.s.seed, "wake-order", epoch)).shuffle(order)
        return order

    def _micro_batch(self, indices: list[int]):
        seqs = [self.data[i] for i in indices]
        width = max(len(s) for s in seqs)
        device = next(self.model.parameters()).device
        input_ids = torch.full((len(seqs), width), self.pad_id, dtype=torch.long)
        attention = torch.zeros((len(seqs), width), dtype=torch.long)
        labels = torch.full((len(seqs), width), -100, dtype=torch.long)
        for row, seq in enumerate(seqs):
            input_ids[row, :len(seq)] = torch.tensor(seq)
            attention[row, :len(seq)] = 1
            labels[row, :len(seq)] = torch.tensor(seq)
        return input_ids.to(device), attention.to(device), labels.to(device)

    def train_epoch(self, max_steps: int | None = None) -> dict:
        """One pass over the wake documents. Returns mean loss and timing."""
        self.model.train()
        order = self._order(self.epoch + 1)
        eb, mb = self.s.effective_batch, self.s.micro_batch
        losses, start = [], time.time()
        for b, batch_start in enumerate(range(0, len(order), eb)):
            if max_steps is not None and b >= max_steps:
                break
            losses.append(self._update(order[batch_start:batch_start + eb], mb))
        self.epoch += 1
        return {"epoch": self.epoch, "loss": sum(losses) / max(1, len(losses)),
                "seconds": time.time() - start, "steps": len(losses)}

    def _update(self, batch: list[int], mb: int) -> float:
        """One optimiser step on one effective batch (indices into self.data). returns its loss."""
        n_targets = sum(len(self.data[i]) - 1 for i in batch)
        total = 0.0
        for m in range(0, len(batch), mb):
            ids, attn, labels = self._micro_batch(batch[m:m + mb])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
                out = self.model(input_ids=ids, attention_mask=attn, labels=labels)
            micro_targets = int((labels[:, 1:] != -100).sum())
            loss = out.loss * (micro_targets / n_targets)
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.s.grad_clip)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.step += 1
        return total



class ConsolidationTrainer(WakeTrainer):
    """The wake trainer over a fixed sequence of records, in the given order, a number of steps at a
    time (S_sleep calibration probes between chunks of steps)."""

    def __init__(self, model, tokenizer, records, settings):
        super().__init__(model, tokenizer, records, settings)
        if len(self.data) % settings.effective_batch:
            raise ValueError("the record sequence must fill whole batches")
        self.cursor = 0

    @property
    def total_steps(self) -> int:
        return len(self.data) // self.s.effective_batch

    def train_steps(self, n: int) -> dict:
        self.model.train()
        eb, mb = self.s.effective_batch, self.s.micro_batch
        losses, tokens, start = [], 0, time.time()
        for _ in range(n):
            if self.cursor >= self.total_steps:
                break
            batch = list(range(self.cursor * eb, (self.cursor + 1) * eb))
            tokens += sum(len(self.data[i]) for i in batch)
            losses.append(self._update(batch, mb))
            self.cursor += 1
        return {"steps": len(losses), "done": self.cursor, "loss": sum(losses) / max(1, len(losses)),
                "tokens": tokens, "seconds": time.time() - start}
