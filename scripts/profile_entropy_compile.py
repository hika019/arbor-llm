"""Capture production-trainer compiler timers in fresh, per-case local caches.

These two-step runs measure compilation only, never model quality or steady
throughput. Timer names are hierarchical: do not add all categories together.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def worker(config, output):
    # Cache variables must be set before importing torch/inductor.
    os.environ.update(TORCHINDUCTOR_CACHE_DIR=str(output / "inductor_cache"),
                      TRITON_CACHE_DIR=str(output / "triton_cache"), CUDA_CACHE_PATH=str(output / "cuda_cache"))
    import torch
    from torch._dynamo.utils import compilation_time_metrics
    import src.train.train as trainer
    sys.argv = ["src.train.train", "--config", str(config), "--benchmark-steps", "2"]
    started = time.perf_counter()
    result = dict(config=str(config), config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        purpose="cold compilation control, not quality/steady-state training",
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(ROOT.glob("src/**/*.py"))})
    try:
        result["exit_code"] = trainer.main()
    finally:
        result.update(elapsed_wall_seconds=time.perf_counter()-started,
            compiler_timers={name: list(values) for name, values in compilation_time_metrics.items()},
            compiler_timer_units="seconds; hierarchy contains nested/overlapping categories, not an additive total",
            cache_policy="fresh TorchInductor/Triton/CUDA cache directories per case; dependencies unchanged")
        (output / "compiler_metrics.json").write_text(json.dumps(result, indent=2)+"\n")


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    cases = ["mb4_ga2", "mb8_ga1", "mb8_ga2", "mb8_ga4", "mb4_ga8"]
    for case in cases:
        output = args.output / case
        output.mkdir()
        config = (args.benchmark / case / "config.yaml").resolve()
        print(f"Cold compilation profile: {case}", flush=True)
        with (output / "stdout.log").open("x") as log:
            subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--worker", "--config", str(config),
                "--output", str(output.resolve())], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                timeout=600, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    if args.worker:
        if not args.config:
            p.error("worker requires config")
        try:
            worker(args.config, args.output)
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
        os._exit(0)
    else:
        if not args.benchmark:
            p.error("benchmark config directory required")
        main(args)
