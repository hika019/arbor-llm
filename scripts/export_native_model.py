"""Export a training checkpoint to the versioned inference-only packed bundle."""
import argparse
from pathlib import Path
import sys

import torch
import yaml
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model.arbor import ArborConfig, ArborModel  # noqa: E402
from src.infer.packed import export_packed  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = yaml.safe_load((args.checkpoint / "config.yaml").read_text(encoding="utf-8"))
    with torch.device("meta"):
        model = ArborModel(ArborConfig.from_dict(cfg["model"]))
    weights = load_file(str(args.checkpoint / "model.safetensors"))
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in weights.items()}, strict=True, assign=True)
    export_packed(model, args.output)
    print(f"exported {args.output}")


if __name__ == "__main__":
    main()
