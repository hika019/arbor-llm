"""Reproducible parallel-vs-sequential prefill benchmark on a small Arbor model.

This measures the Python reference engine, not pretrained model quality.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model.arbor import ArborModel, ArborConfig, ArborByteGenerator  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--bytes", type=int, default=256)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(5)
    cfg = ArborConfig(hidden_size=64, num_heads=4, num_kv_heads=2, intermediate_size=128,
                       num_hidden_layers=2, local_hidden_size=32, local_num_heads=2,
                       local_num_kv_heads=1, local_intermediate_size=64, num_local_encoder_layers=1,
                       num_local_decoder_layers=1, max_bytes=args.bytes + 1,
                       patch_size=16, cross_attn_k=2, cross_attn_heads=2, hash_ngram_sizes=(), bitnet=False)
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    model = ArborModel(cfg).to(device=args.device, dtype=dtype).eval()
    ids = [80 + i % 40 for i in range(args.bytes)]
    results = {}
    with torch.inference_mode():
        for mode in ("sequential", "parallel"):
            times, peaks, device_times = [], [], []
            for repeat in range(args.repeats + 1):
                gen = ArborByteGenerator(model)
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                if args.device.startswith("cuda"):
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                if mode == "parallel":
                    logits = gen.prefill(ids)
                else:
                    for token in ids:
                        logits = gen.push(token)
                if args.device.startswith("cuda"):
                    end.record()
                    torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                if repeat:
                    times.append(elapsed)
                    if args.device.startswith("cuda"):
                        peaks.append(torch.cuda.max_memory_allocated())
                        device_times.append(begin.elapsed_time(end))
                if mode == "sequential":
                    reference = logits.clone()
                else:
                    tolerance = 2e-5 if args.dtype == "fp32" else 0.02
                    torch.testing.assert_close(logits, reference, atol=tolerance, rtol=tolerance)
            results[mode] = dict(median_ms=statistics.median(times), min_ms=min(times), max_ms=max(times),
                                  cuda_peak_bytes=max(peaks) if peaks else None,
                                  cuda_event_median_ms=statistics.median(device_times) if device_times else None)
    body = json.dumps(dict(torch=torch.__version__, device=args.device, dtype=str(dtype), bytes=args.bytes,
                            repeats=args.repeats, results=results), indent=2)
    print(body)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body, encoding="utf-8")


if __name__ == "__main__":
    main()
