"""Measurements for the fixed-only PROC-08 pilot. No optimizer or data sampling."""

import hashlib
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F
import yaml

from scripts.retry_arbor_calibration import save_json
from src.train.train import entropy_patching_metadata

DOMAINS = ("fineweb2_ja", "wikipedia_ja", "fineweb_edu_en", "finemath_4plus", "opc_code_web")
KEYS = ("input_ids", "labels", "patch_starts")
MODULES = ["global_norm", "global_to_local", "patch_proj", "head"] + [
    f"{name}.{i}"
    for name, n in (("global_layers", 12), ("decoder_layers", 2), ("decoder_cross_attn", 2))
    for i in range(n)
]


def fingerprint(tensors):
    h = hashlib.sha256()
    for t in tensors:
        value = t.detach().cpu().contiguous()
        h.update(json.dumps([str(value.dtype), list(value.shape)]).encode())
        h.update(value.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def append(path, **row):
    with path.open("a", encoding="utf8") as f:
        print(json.dumps(row, allow_nan=False), file=f)


def check_model(model):
    counts = [sum(p.numel() for p in model.parameters() if p.requires_grad == flag) for flag in (True, False)]
    if (
        counts != [98_824_448, 41_697_024]
        or model.entropy_model.training
        or any(p.requires_grad or p.dtype != torch.float32 for p in model.entropy_model.parameters())
    ):
        raise ValueError(f"Unexpected parameters or entropy mode: {counts}")
    for name in MODULES:
        model.get_submodule(name)
    return counts


class Observer:
    def __init__(self, out):
        self.out = Path(out)
        self.compile_seconds = 0.0

    def initial(self, model, cfg, entropy):
        from torch._dynamo.callback import on_compile_start, on_compile_end

        # Installed only in the dedicated training subprocess.
        @on_compile_start
        def started(*args):
            self.compile_start = time.perf_counter()

        @on_compile_end
        def ended(*args):
            self.compile_seconds += time.perf_counter() - self.compile_start

        counts = check_model(model)
        (self.out / "configs/resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        save_json(self.out / "initial.json", dict(parameters=counts, entropy=entropy))

    def begin_step(self):
        self.compile_seconds = 0.0
        torch.cuda.reset_peak_memory_stats()
        self.batches = []

    def consumed(self, *tensors):
        self.batches.append(tuple(t.detach().clone() for t in tensors))

    def before_update(self, loss, norm, lr):
        self.values = dict(loss=float(loss), preclip_norm=float(norm), lr=float(lr))
        if len(self.batches) != 8 or not all(map(math.isfinite, self.values.values())):
            raise ValueError(f"Invalid update: {len(self.batches)} microbatches, {self.values}")
        self.hashes = {key: fingerprint(ts) for key, ts in zip(KEYS, zip(*self.batches), strict=True)}

    def updated(self, step, consumed, size, start):
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        append(
            self.out / "steps.jsonl",
            step=step,
            **self.values,
            sha256=self.hashes,
            consumed_bytes=consumed["bytes"],
            raw_byte_targets=consumed["raw_byte_targets"],
            seconds=elapsed,
            bytes_per_second=size / elapsed,
            peak_vram=torch.cuda.max_memory_allocated(),
            dynamo_compile_seconds=self.compile_seconds,
            phase="warmup" if step <= 20 else "decay" if step > 160 else "steady",
        )

    def validated(self, step, metrics, cache, save_seconds, validation_seconds):
        path = self.out / "validation.jsonl"
        for domain in (*DOMAINS, "mean"):
            prefix = domain + "_raw_byte_"
            row = dict(
                step=step,
                domain=domain,
                nll=metrics[prefix + "nll"],
                raw_byte_count=int(metrics[prefix + "count"]),
                bpb=metrics[prefix + "bpb"],
            )
            if domain == "mean":
                row.update(
                    macro_bpb=metrics["macro_mean_bpb"],
                    save_seconds=save_seconds,
                    validation_seconds=validation_seconds,
                )
            else:
                row["sha256"] = fingerprint(b[k] for b in cache[domain] for k in KEYS)
            append(path, **row)


def gradient_stats(module):
    params = list(module.parameters())
    grads = [p.grad for p in params if p.grad is not None]
    n = sum(g.numel() for g in grads)
    norm = math.sqrt(sum(float(g.float().square().sum()) for g in grads)) if n else None
    finite = math.isfinite(norm) if n else None
    return dict(
        elements=n,
        missing_parameters=len(params) - len(grads),
        finite=finite,
        l2=norm if finite else None,
        rms=norm / math.sqrt(n) if finite else None,
    )


def measure_pair(model, ids, pair, step, out, backward):
    from scripts.diagnose_global_contribution import unpacked_forward

    x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
    model.zero_grad(set_to_none=True)
    with torch.no_grad(), torch.autocast(x.device.type, dtype=torch.bfloat16):
        starts = model.compute_patch_starts(x)
    counts = starts.sum(1).tolist()
    common = min(counts)
    mask = starts.long().cumsum(1) <= common
    meta = dict(step=step, domain=pair["domain"], pair_id=pair["pair_id"])
    digest = fingerprint((x, y, starts, mask))
    original = model._run_global
    for mode in ("normal", "zero", "swap"):

        def intervene(*args, **kwargs):
            g = original(*args, **kwargs)
            if mode == "zero":
                return torch.zeros_like(g)
            if mode == "swap":
                return torch.cat((g[:, :common].flip(0), g[:, common:]), dim=1)
            return g

        grad = backward and mode == "normal"
        with torch.set_grad_enabled(grad), patch.object(model, "_run_global", intervene):
            with torch.autocast(x.device.type, dtype=torch.bfloat16):
                logits = unpacked_forward(model, x, starts).logits
            losses = F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none")
            if grad:
                losses[mask].mean().backward()
                for name in MODULES:
                    append(
                        out / "gradients.jsonl",
                        **meta,
                        module=name,
                        **gradient_stats(model.get_submodule(name)),
                    )
                model.zero_grad(set_to_none=True)
        for start in (0, 512):
            selected = losses.detach()[:, start:][mask[:, start:]]
            n, nll = selected.numel(), float(selected.double().sum())
            append(
                out / "interventions.jsonl",
                **meta,
                documents=pair["documents"],
                condition=mode,
                start=start,
                patch_counts=counts,
                common=common,
                sha256=digest,
                raw_byte_count=n,
                nll=nll,
                bpb=nll / n / math.log(2) if n else None,
                reason=None if n else "empty common range",
            )


def diagnose(ckpt, step, pairs, docs, out, expected):
    from src.infer.generate import load_inference_model

    cfg = yaml.safe_load((ckpt / "config.yaml").read_text())
    cfg["model"]["global_attn_impl"] = "sdpa"
    model = load_inference_model(ckpt, cfg, torch.device("cuda"), freeze_bitlinear=False)
    check_model(model)
    actual = entropy_patching_metadata(model, torch.bfloat16)["weight_sha256"]
    if actual != expected:
        raise ValueError(f"Entropy weights changed at step {step}")
    seen = set()
    for pair in pairs:
        ids = torch.tensor([list(docs[k][:2049]) for k in pair["documents"]], device="cuda") + 4
        measure_pair(model, ids, pair, step, out, pair["domain"] not in seen)
        seen.add(pair["domain"])
    return actual
