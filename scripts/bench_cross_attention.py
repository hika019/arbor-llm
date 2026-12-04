"""Compare reference vs bounded-intermediate segmented cross attention.

Reports forward/backward wall time and CUDA peak allocation. CPU allocation
volume is a profiler diagnostic, not peak resident memory. No boundary changes.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model.arbor import CrossAttention  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--bytes", type=int, default=1024)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--patches", type=int, default=64)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--output", type=Path)
    p.add_argument("--compile", action="store_true", help="Compare torch.compile forward/backward paths")
    args = p.parse_args()
    if args.compile:
        from torch._inductor import config as inductor_config
        inductor_config.compile_threads = 2
    torch.manual_seed(3)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    module = CrossAttention(args.hidden, args.heads, 1e-5, False, "bf16", 1.0).to(device=device, dtype=dtype)
    q = torch.randn(2, args.patches, 2, args.hidden, device=device, dtype=dtype, requires_grad=True)
    kv = torch.randn(2, args.bytes, args.hidden, device=device, dtype=dtype, requires_grad=True)
    pid = (torch.arange(args.bytes, device=device) * args.patches // args.bytes).expand(2, -1)
    valid = torch.ones_like(pid, dtype=torch.bool)
    results = dict(device=str(device), torch=torch.__version__, shape=vars(args).copy(), results={})
    results["shape"].pop("output")
    backends = ["reference"] + (["chunked"] if hasattr(module, "forward_segments_chunked") else [])
    for name in backends:
        fn = module.forward_segments if name == "reference" else module.forward_segments_chunked
        if args.compile:
            fn = torch.compile(fn)
        def step():
            module.zero_grad(set_to_none=True)
            q.grad = kv.grad = None
            fn(q, kv, pid, valid).square().mean().backward()
        warmup_start = time.perf_counter()
        for _ in range(3):
            step()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        warmup_seconds = time.perf_counter() - warmup_start
        times = []
        device_times = []
        for _ in range(args.repeats):
            if device.type == "cuda":
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
            t = time.perf_counter()
            step()
            if device.type == "cuda":
                end.record()
                torch.cuda.synchronize()
                device_times.append(begin.elapsed_time(end))
            times.append(1000 * (time.perf_counter() - t))
        with torch.profiler.profile(profile_memory=True) as prof:
            step()
        results["results"][name] = dict(
            median_ms=statistics.median(times), min_ms=min(times), max_ms=max(times),
            cpu_positive_self_alloc_bytes=sum(max(0, e.self_cpu_memory_usage) for e in prof.key_averages()),
            cuda_peak_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
            cuda_event_median_ms=statistics.median(device_times) if device_times else None,
            warmup_compile_seconds=warmup_seconds,
        )
    body = json.dumps(results, indent=2)
    print(body)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body, encoding="utf-8")


if __name__ == "__main__":
    main()
