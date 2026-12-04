"""Frozen-checkpoint interventions; exploratory, never a retraining ablation.

Checkpoint metadata is evidence, not proof of creation date or provenance.
All treatments reuse the same request context, entropy boundaries and targets.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pyarrow.parquet as pq
import torch
import triton
import yaml
from src.infer.generate import load_inference_model


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(logits, labels):
    loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="none").view_as(labels)
    mask = labels >= 4
    result = {}
    # Distance from request start, not proof that a target requires that context.
    for lo, hi in [(0, 64), (64, 256), (256, 512), (512, labels.size(1)), (0, labels.size(1))]:
        valid = mask[:, lo:hi]
        count = valid.sum().item()
        result[f"{lo}:{hi}"] = dict(raw_targets=count, nll_sum=loss[:, lo:hi][valid].sum().item(),
                                    bpb=loss[:, lo:hi][valid].mean().item() / math.log(2) if count else None)
    return result


def unpacked_forward(model, ids, starts):
    """Reuse fixed request boundaries with the dynamic unpacked-forward shape.

    Passing explicit starts otherwise selects the training packer's fixed K,
    which need not fit an independently evaluated request.
    """
    packed_count = model.cfg.seq_patches
    model.cfg.seq_patches = max(1, int(starts.sum(1).max()))
    try:
        return model(ids, patch_starts=starts)
    finally:
        model.cfg.seq_patches = packed_count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--corpus", type=Path, default=Path("logs/research_mixture_20261204"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--bytes", type=int, default=1024)
    args = p.parse_args()
    if args.bytes < 2 or args.pairs < 1:
        p.error("--bytes must be >=2 and --pairs must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    config_path = args.checkpoint / "config.yaml"
    cfg = yaml.safe_load(config_path.read_text())
    saved_config = cfg["model"].copy()
    cfg["model"]["global_attn_impl"] = "sdpa"
    meta = json.loads((args.checkpoint / "meta.json").read_text())
    result = dict(head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  checkpoint=str(args.checkpoint), checkpoint_sha256=sha(args.checkpoint / "model.safetensors"),
                  saved_config=saved_config, effective_config=cfg["model"],
                  config_sha256=sha(config_path), checkpoint_git_sha=meta.get("git_sha"),
                  checkpoint_git_dirty=meta.get("git_dirty"), checkpoint_step=meta.get("global_step"),
                  checkpoint_creation_time=meta.get("created_at_utc") or "unverified; filesystem mtime not used as evidence",
                  checkpoint_provenance="unverified metadata; strict weight compatibility checked below",
                  checkpoint_consumed_bytes=meta.get("extra", {}).get("consumed_bytes"),
                  torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__,
                  gpu=torch.cuda.get_device_name(), seed=42, precision="BF16 autocast", synthetic=False,
                  request_bytes=args.bytes,
                  interpretation="Frozen interventions only; window128 is an untrained mask intervention. Position reversal may expose future states and is not causal evaluation.",
                  evaluation_patch_allocation="Dynamic max(real request patch counts), identical to unpacked forward",
                  source_sha256={str(f): sha(f) for f in [Path(__file__), Path("src/model/arbor.py"), Path("src/model/bitlinear.py")]},
                  datasets={}, measurements=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(result, indent=2))
    model = load_inference_model(args.checkpoint, cfg, torch.device("cuda"), freeze_bitlinear=False)
    result["strict_loaded"] = True
    original_global = model._run_global
    original_window = model.cfg.local_attn_window
    save()
    try:
        for path in sorted(args.corpus.glob("*/validation.parquet")):
            texts = pq.read_table(path, columns=["text"])["text"].to_pylist()[:2 * args.pairs]
            result["datasets"][path.parent.name] = dict(path=str(path), sha256=sha(path), documents=len(texts))
            for pair in range(len(texts) // 2):
                length = min(model.cfg.max_bytes, args.bytes)
                tokens = torch.full((2, length + 1), 3, device="cuda", dtype=torch.long)
                for row, text in enumerate(texts[pair * 2:pair * 2 + 2]):
                    values = [1] + [v + 4 for v in text.encode("utf-8")[:length - 1]] + [2]
                    tokens[row, :len(values)] = torch.tensor(values, device="cuda")
                x, labels = tokens[:, :-1], tokens[:, 1:]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    starts = model.compute_patch_starts(x)
                counts = starts.sum(1).tolist()
                common_labels = labels.clone()
                common_labels[(starts.long().cumsum(1) - 1) >= min(counts)] = -100
                for window in [original_window, 128]:
                    model.cfg.local_attn_window = window
                    global_stats = {}
                    for mode in ["normal", "zero", "swapped_series", "reversed_positions"]:
                        def changed(patches, attn_mask, patch_doc):
                            output = original_global(patches, attn_mask, patch_doc)
                            if mode == "normal":
                                active = output[:, 1:min(counts)].float()
                                global_stats.update(active_common_positions=max(0, min(counts) - 1),
                                    rms=active.square().mean().sqrt().item() if active.numel() else None,
                                    relative_series_l2=((active[0] - active[1]).norm() / active[0].norm().clamp_min(1e-30)).item(),
                                    relative_position_deviation=((active - active.mean(1, keepdim=True)).norm()
                                                                 / active.norm().clamp_min(1e-30)).item() if active.numel() else None)
                            if mode == "zero":
                                return torch.zeros_like(output)
                            if mode == "swapped_series":
                                swapped = output.clone()
                                common = min(counts)
                                swapped[:, :common] = output.flip(0)[:, :common]
                                return swapped
                            if mode == "reversed_positions":
                                output = output.clone()
                                for row, count in enumerate(counts):
                                    output[row, 1:count] = output[row, 1:count].flip(0)
                            return output
                        model._run_global = changed
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = unpacked_forward(model, x, starts).logits
                        value = dict(domain=path.parent.name, pair=pair, local_window=window, intervention=mode,
                                     patch_counts=counts, swap_shared_patch_count=min(counts), metrics=metrics(logits, labels),
                                     common_patch_metrics=metrics(logits, common_labels), global_statistics=global_stats.copy())
                        result["measurements"].append(value)
                    save()
                print(path.parent.name, pair, counts, flush=True)
        model._run_global = original_global
        model.cfg.local_attn_window = original_window
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = unpacked_forward(model, x, starts).logits
            loss = torch.nn.functional.cross_entropy(logits.float()[labels >= 4], labels[labels >= 4])
        loss.backward()
        groups = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                group = name.split(".")[0]
                item = groups.setdefault(group, dict(squared_norm=0., parameters_with_grad=0, elements_with_grad=0, finite=True))
                item["squared_norm"] += param.grad.float().square().sum().item()
                item["parameters_with_grad"] += 1
                item["elements_with_grad"] += param.numel()
                item["finite"] &= torch.isfinite(param.grad).all().item()
        result["gradient_flow_last_pair"] = dict(domain=path.parent.name, loss=loss.item(), groups=groups)
        result["status"] = "measured"
    except Exception as exc:
        result.update(status="failed", error=repr(exc))
        raise
    finally:
        model._run_global = original_global
        model.cfg.local_attn_window = original_window
        save()


if __name__ == "__main__":
    main()
