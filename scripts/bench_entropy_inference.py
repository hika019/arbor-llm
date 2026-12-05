"""Measured frozen ByteLM forward, streaming prefill and cached decode costs.

Uses the existing PyTorch paths and real held-out bytes. Reports theoretical
matmul FLOPs separately; NVML controller utilization is not achieved bandwidth.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scripts.evaluate_entropy_research import Stream, lane, restore


def measure(fn, repeats, device):
    for _ in range(5):
        fn()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize(device)
        times.append((time.perf_counter()-start)*1000)
    return dict(mean_wall_ms=float(np.mean(times)), p50_wall_ms=float(np.median(times)),
                p95_wall_ms=float(np.quantile(times, .95)), repeats=repeats, warmups=5,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device))


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    device = torch.device("cuda")
    lm, provenance = restore(args.checkpoint, device)
    tokens, *_ = lane(args.snapshot / "source_00", "validation")
    if len(tokens) < 8192:
        raise ValueError("At least 8192 real held-out input tokens required")
    model = provenance["config"]["model"]
    h, layers = model["hidden_size"], model["num_hidden_layers"]
    kv = h//model["num_heads"]*model["num_kv_heads"]
    theoretical = layers*(4*h*h+4*h*kv+6*h*model["intermediate_size"]+4*h*model["attention_window"])+2*h*260
    result = dict(checkpoint=provenance, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
        cuda=torch.version.cuda, parameters=sum(p.numel() for p in lm.parameters()),
        parameter_storage_bytes=sum(p.numel()*p.element_size() for p in lm.parameters()),
        theoretical_matmul_flops_per_input_byte=theoretical,
        flops_definition="Dense forward matmuls plus full-window attention approximation; excludes norms, activations, memory operations and compiler effects",
        achieved_memory_bandwidth_gbps=None,
        achieved_bandwidth_status="not measured; no working memory-throughput counter available in this environment",
        measurements={}, precision="FP32 parameters, BF16 compute", fixed_threshold=2.)
    for batch in (1, 4):
        x = tokens[:8192].repeat(batch, 1).to(device)
        def forward():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return lm.boundary_entropy(x)
        measured = measure(forward, args.repeats, device)
        raw_count = int(((tokens[:8192] >= 4) & (tokens[:8192] < 260)).sum())*batch
        measured.update(input_slots_per_call=x.numel(), input_raw_byte_count=raw_count,
                        input_raw_bytes_s=raw_count*1000/measured["mean_wall_ms"],
                        implementation="existing eager full forward; includes 260-way entropy, no compile override")
        result["measurements"][f"frozen_forward_batch{batch}_8192"] = measured
    for length in (128, 1024, 8192):
        x = tokens[:length][None].to(device)
        def prefill():
            logp = Stream(lm, device, True)(x).float().log_softmax(-1)
            return -(logp.exp()*logp).sum(-1)
        measured = measure(prefill, args.repeats, device)
        measured.update(input_bytes=length, implementation="fresh source-lane KV, streaming forward including 260-way entropy")
        result["measurements"][f"prefill_{length}"] = measured
    stream = Stream(lm, device, True)
    stream(tokens[:1024][None].to(device))
    suffix = tokens[1024:1024+args.repeats+5][None].to(device)
    cursor = 0
    def decode():
        nonlocal cursor
        x = suffix[:, cursor:cursor+1]
        cursor += 1
        logp = stream(x).float().log_softmax(-1)
        return -(logp.exp()*logp).sum(-1)
    measured = measure(decode, args.repeats, device)
    measured.update(input_slots_per_call=1, implementation="existing streaming KV reference plus 260-way entropy, consecutive observed held-out tokens; includes Python submission/synchronization, excludes sampling and H2D")
    result["measurements"]["incremental_decode"] = measured
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(result["measurements"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=100)
    args = p.parse_args()
    if args.repeats < 10:
        p.error("at least 10 repetitions required")
    with torch.inference_mode():
        main(args)
