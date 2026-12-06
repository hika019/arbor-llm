"""Raw-byte likelihood and training objective are separate metrics.

Labels are already next-token aligned. IDs 4..259 are raw bytes; special IDs
contribute only to the objective. -100 contributes to neither denominator.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def byte_metric_sums(logits: torch.Tensor, labels: torch.Tensor, *, inputs=None,
                     patch_starts=None, eos_token_id: int = 2, byte_offset: int = 4) -> dict[str, torch.Tensor]:
    losses = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(),
                            ignore_index=-100, reduction="none").reshape_as(labels)
    valid = labels != -100
    raw = (labels >= byte_offset) & (labels < byte_offset + 256)
    sums = dict(raw_byte_nll=(losses * raw).sum(), raw_byte_count=raw.sum(),
                objective_nll=(losses * valid).sum(), objective_count=valid.sum())
    positions = torch.arange(labels.size(1), device=labels.device).expand_as(labels)
    groups = {}
    if inputs is not None:
        reset = F.pad(inputs[:, :-1] == eos_token_id, (1, 0), value=True)
        distance = positions - torch.where(reset, positions, 0).cummax(1).values
        for lo, hi, name in ((0, 128, "0_127"), (128, 512, "128_511"), (512, None, "512_plus")):
            groups[f"raw_context_{name}"] = (distance >= lo) & ((distance < hi) if hi else True)
    if patch_starts is not None:
        offset = positions - torch.where(patch_starts, positions, 0).cummax(1).values
        groups["raw_patch_first4"] = offset < 4
        groups["raw_patch_rest"] = offset >= 4
    for name, mask in groups.items():
        mask = mask & raw
        sums[f"{name}_nll"], sums[f"{name}_count"] = (losses * mask).sum(), mask.sum()
    return sums


def finalize_byte_metrics(sums: dict[str, float]) -> dict[str, float]:
    out = dict(sums)
    for prefix in [key.removesuffix("_count") for key in sums if key.endswith("_count")]:
        count = sums[f"{prefix}_count"]
        if count:
            out[f"{prefix}_bpb"] = sums[f"{prefix}_nll"] / count / math.log(2)
            out[f"{prefix}_nll_mean"] = sums[f"{prefix}_nll"] / count
    return out


def byte_metrics(logits: torch.Tensor, labels: torch.Tensor, **kwargs) -> dict[str, float]:
    return finalize_byte_metrics({k: float(v.detach().cpu())
                                  for k, v in byte_metric_sums(logits, labels, **kwargs).items()})
