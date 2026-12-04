"""バイトレベル perplexity 評価."""
from __future__ import annotations

import math
from typing import Iterable

import torch
from src.eval.metrics import byte_metrics


@torch.no_grad()
def byte_perplexity(model: torch.nn.Module, loader: Iterable[dict[str, torch.Tensor]],
                    device: torch.device, max_batches: int | None = None) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    try:
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            inputs = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            args = (inputs, batch["patch_starts"].to(device)) if "patch_starts" in batch else (inputs,)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(*args)
            metrics = byte_metrics(out.logits, labels)
            total_loss += metrics["raw_byte_nll"]
            total_tokens += metrics["raw_byte_count"]
    finally:
        model.train(was_training)
    if not total_tokens:
        raise ValueError("evaluation contains no valid raw-byte targets")
    return math.exp(total_loss / total_tokens)
