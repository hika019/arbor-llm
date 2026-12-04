"""Isolate forward scatter and backward gather atomics from model/STE/RNG."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.diagnose_gradient_replay import difference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.manual_seed(42)
    # Irregular contiguous segments, without any model or quantization.
    lengths = torch.randint(1, 32, (512,), device="cuda")
    pid = torch.repeat_interleave(torch.arange(512, device="cuda"), lengths)
    index = pid[None, :, None].expand(1, -1, 768)
    upstream = torch.randn(index.shape, device="cuda")
    result = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                  seed=42, lengths=lengths.cpu().tolist(), cases=[])
    oracle = torch.zeros(1, 512, 768, device="cuda")
    torch.use_deterministic_algorithms(True)
    oracle.scatter_add_(1, index, upstream)
    for dtype in (torch.float32, torch.bfloat16):
        source = upstream.to(dtype)
        for deterministic in (False, True):
            torch.use_deterministic_algorithms(deterministic)
            scatters, gathers = [], []
            for _ in range(4):
                scatters.append(torch.zeros(1, 512, 768, device="cuda", dtype=dtype).scatter_add(1, index, source))
                x = torch.zeros(1, 512, 768, device="cuda", dtype=dtype, requires_grad=True)
                x.gather(1, index).backward(source)
                gathers.append(x.grad)
            result["cases"].append(dict(dtype=str(dtype), deterministic=deterministic,
                scatter_replays=[difference(scatters[0], v) for v in scatters[1:]],
                gather_backward_replays=[difference(gathers[0], v) for v in gathers[1:]],
                gather_backward_vs_fp32=difference(oracle, gathers[0])))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
