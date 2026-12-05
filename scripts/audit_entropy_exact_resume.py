"""Real 83M deterministic FP32/eager trainer replay on pinned, shuffled snapshots.

This is a correctness control, never a short-run quality comparison. Guarantees
do not extend to BF16/compiled reductions or data-stage transitions.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(args):
    import yaml
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    base = yaml.safe_load(args.config.read_text())
    base["data"].update(context_length=1024, seed=4, resume_mode="exact")
    base["speed"].update(precision="fp32", param_dtype="fp32", torch_compile=False,
        micro_batch_size=1, grad_accum_steps=1, cpu_prefetch_depth=0, cuda_prefetch=False)
    base["optim"].update(total_steps=16, warmup_steps=4)
    base["checkpoint"].update(save_every_steps=8, raw_byte_milestones=[8192], keep_last_k=4, async_save=False)
    base["validation"] = dict(enabled=False)
    base["sampling"] = dict(enabled=False)
    for label in ("continuous", "split", "resumed"):
        cfg = copy.deepcopy(base)
        cfg["checkpoint"]["dir"] = str(output / label)
        (output / f"{label}.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    shim = output / "run_control.py"
    shim.write_text('''import sys
from pathlib import Path
sys.path.insert(0, sys.argv.pop(1))
import torch
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
from scripts.run_research_pilot import run
import src.train.train as trainer
config = Path(sys.argv[1])
resume = sys.argv[2] if len(sys.argv) > 2 else None
original_main = trainer.main
def bounded_main():
    if config.stem == "split":
        sys.argv += ["--stop-after-raw-bytes", "8192"]
    return original_main()
trainer.main = bounded_main
sys.argv = ["src.train.train", "--config", str(config)]
if config.stem == "split":
    sys.argv += ["--stop-after-raw-bytes", "8192"]
run(config, resume=resume, record_batches=True)
''')
    env = os.environ | {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    for label in ("continuous", "split", "resumed"):
        command = [sys.executable, "-u", str(shim), str(ROOT), str(output / f"{label}.yaml")]
        if label == "resumed":
            command.append(str(output / "split/latest"))
        print(f"Exact-resume control: {label}", flush=True)
        with (output / f"{label}.log").open("x") as stream:
            subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                           timeout=600, check=True)
    split_meta = json.loads((output / "split/latest/meta.json").read_text())
    subprocess.run([sys.executable, str(ROOT / "scripts/compare_exact_resume.py"),
        "--continuous", str(output / "continuous"), "--resumed", str(output / "resumed"),
        "--split", str(split_meta["global_step"]), "--final-step", "16", "--output", str(output / "comparison.json")],
        cwd=ROOT, check=True)
    comparison = json.loads((output / "comparison.json").read_text())
    metas = [json.loads((output / label / "latest/meta.json").read_text()) for label in ("continuous", "resumed")]
    comparison["raw_target_counts_equal"] = metas[0]["extra"]["consumed_raw_byte_targets"] == metas[1]["extra"]["consumed_raw_byte_targets"]
    comparison["source_raw_counters_equal"] = metas[0]["extra"]["source_raw_counters"] == metas[1]["extra"]["source_raw_counters"]
    comparison["scope_verified"] &= comparison["raw_target_counts_equal"] and comparison["source_raw_counters_equal"]
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2)+"\n")
    if not comparison["scope_verified"]:
        raise RuntimeError("Deterministic 83M exact replay did not match; inspect comparison.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
