"""Generate isolated ByteLM size comparisons without changing the 83M baseline.

Usage: python scripts/make_entropy_size_configs.py --output-dir logs/entropy_sizes
The copied data/optimizer/window/precision settings are identical across sizes.
Pin dataset revisions before starting a quality comparison.
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model.arbor import ByteLM  # noqa: E402


SIZES = {
    "small_19m": (512, 6, 8, 1536),
    "medium_38m": (512, 12, 8, 1536),
    "medium_41m": (768, 6, 12, 2304),
    "large_55m": (768, 8, 12, 2304),
    "baseline_83m": (768, 12, 12, 2304),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("configs/entropy_lm.yaml"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    baseline = yaml.safe_load(args.baseline.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for label, (hidden, layers, heads, ffn) in SIZES.items():
        cfg = copy.deepcopy(baseline)
        cfg["run_name"] = f"entropy_size_{label}"
        cfg["checkpoint"]["dir"] = f"./checkpoints/{cfg['run_name']}"
        cfg["model"].update(hidden_size=hidden, num_hidden_layers=layers,
                            num_heads=heads, num_kv_heads=4, intermediate_size=ffn)
        path = args.output_dir / f"{label}.yaml"
        # Exclusive creation: existing pilot configs/results are never replaced.
        with path.open("x", encoding="utf-8") as stream:
            yaml.safe_dump(cfg, stream, allow_unicode=True, sort_keys=False)
        with torch.device("meta"):
            model = ByteLM(cfg["model"])
        count = sum(p.numel() for p in model.parameters())
        print(f"{label}: params={count:,} BF16_weights_MB={count * 2 / 1e6:.3f} config={path}")


if __name__ == "__main__":
    main()
