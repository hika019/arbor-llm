"""Collect measured pilot results without reading model tensors into memory."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import struct

import yaml


def summarize(root):
    results = []
    for directory in root.iterdir():
        if not directory.is_dir() or not (directory / "metrics.jsonl").is_file():
            continue
        checkpoints = sorted(p for p in directory.glob("step_*") if not p.name.endswith(".tmp"))
        if not checkpoints:
            continue
        final = checkpoints[-1]
        meta = json.loads((final / "meta.json").read_text())
        cfg = yaml.safe_load((final / "config.yaml").read_text())
        records = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
        train = [r for r in records if "loss" in r]
        gradients = [json.loads(line) for line in (directory / "gradient_updates.jsonl").read_text().splitlines()]
        with (final / "model.safetensors").open("rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        params = {k: math.prod(v["shape"]) for k, v in header.items() if k != "__metadata__"}
        arch = cfg["model"].get("arch", "arbor")
        linear = {k: count for k, count in params.items() if len(header[k]["shape"]) == 2
                  and not any(part in k for part in ["embed", "byte_emb.", "hash_emb.", "ngram", "entropy_model"])}
        consumed = meta["extra"]["consumed_bytes"]
        steps = meta["global_step"]
        context = cfg["model"]["max_bytes"] if arch == "arbor" else cfg["data"]["context_length"]
        micro = cfg["speed"]["micro_batch_size"]
        accum = cfg["speed"]["grad_accum_steps"]
        global_linear = sum(v for k, v in linear.items() if k.startswith("global_layers."))
        local_linear = sum(linear.values()) - global_linear
        padded_tokens = steps * micro * accum * context
        patch_tokens = steps * micro * accum * cfg["model"].get("seq_patches", 0)
        # Dense-equivalent linear FLOPs: fwd+dX+dW. Lookup tables and frozen
        # entropy weights must not be multiplied by six as active trainable GEMMs.
        flops = 6 * (global_linear * patch_tokens + local_linear * padded_tokens)
        frozen_entropy_linear = sum(v for k, v in params.items() if k.startswith("entropy_model.")
                                    and len(header[k]["shape"]) == 2 and "embed" not in k)
        raw_count, steady_rates = 0, []
        previous_step = 0
        for row in train:
            count = sum((row.get("byte_kind_bpb") or {}).get(f"{kind}_count", 0)
                        for kind in ["ascii", "utf8_lead", "utf8_cont"])
            raw_count += count
            delta = row["step"] - previous_step
            previous_step = row["step"]
            denominator = delta * micro * accum * (row.get("bytes_per_seq") or context)
            if row.get("phase") == "steady" and denominator:
                steady_rates.append(row["bytes_s"] * count / denominator)
        result = dict(run=directory.name, status="trained", step=steps, parameters=sum(params.values()),
            initial_logged_loss=train[0]["loss"], final_loss=train[-1]["loss"],
            validation_bpb=meta["extra"].get("validation", {}).get("mean_bpb"),
            domain_bpb={k: v for k, v in (meta["extra"].get("validation") or {}).items()
                        if k.endswith("_bpb") and not k.startswith("mean_")},
            consumed_input_bytes=consumed, valid_raw_target_bytes_logged=raw_count,
            median_steady_valid_bytes_s=statistics.median(steady_rates) if steady_rates else None,
            peak_allocated_gib=max(g["peak_allocated"] for g in gradients)/2**30,
            peak_reserved_gib=max(g["peak_reserved"] for g in gradients)/2**30,
            finite_gradients=all(g["finite"] for g in gradients),
            update_steps_observed=sum(g["sampled_update_l2"] > 0 for g in gradients),
            dense_equivalent_linear_training_flops=flops,
            frozen_entropy_linear_forward_flops_approx=2*frozen_entropy_linear*padded_tokens,
            flops_note="Linear GEMMs only at padded axes; excludes attention products, quantization, optimizer, packer, and entropy lookback/re-scoring. Not hardware integer operation counts.",
            throughput_note="Includes diagnostic gradient/update hooks; some steady intervals include checkpoint/validation overhead. Not optimized production throughput.",
            checkpoint=str(final))
        if arch == "byte_lm":
            window = min(context, cfg["model"].get("attention_window") or context)
            pairs = window * (window + 1) // 2 + (context - window) * window
            attention_flops = (12 * cfg["model"]["num_hidden_layers"] * cfg["model"]["hidden_size"]
                               * pairs * steps * micro * accum)
            result["attention_training_flops_upper_estimate"] = attention_flops
            result["model_training_flops_estimate"] = flops + attention_flops
            result["model_flops_estimate_note"] = (
                "Dense-equivalent linear + causal-window QK/PV forward/backward; ignores document resets, "
                "elementwise/norm/loss/embedding ops, optimizer and packing. Not measured hardware FLOPs.")
        manifest = directory / "pilot_manifest.json"
        if manifest.exists():
            result["elapsed_seconds"] = json.loads(manifest.read_text()).get("elapsed_seconds")
        results.append(result)
    (root / "summary.json").write_text(json.dumps(results, indent=2))
    columns = ["run", "step", "parameters", "final_loss", "validation_bpb", "median_steady_valid_bytes_s",
               "peak_allocated_gib", "consumed_input_bytes", "valid_raw_target_bytes_logged",
               "dense_equivalent_linear_training_flops", "elapsed_seconds"]
    with (root / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps([{k: r.get(k) for k in columns} for r in results], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    summarize(p.parse_args().root)
