"""Compare recorded production-trainer replays and complete CPU weight tensors."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--continuous", type=Path, required=True)
    p.add_argument("--resumed", type=Path, required=True)
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--final-step", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    batches = jsonl(args.continuous / "batches.jsonl")
    resumed_batches = jsonl(args.resumed / "batches.jsonl")
    continuous = [g for g in jsonl(args.continuous / "gradient_updates.jsonl") if g["step"] > args.split]
    resumed = jsonl(args.resumed / "gradient_updates.jsonl")
    if (len(batches) != args.final_step or len(resumed_batches) != args.final_step - args.split
            or [g["step"] for g in continuous] != list(range(args.split + 1, args.final_step + 1))
            or [g["step"] for g in resumed] != list(range(args.split + 1, args.final_step + 1))):
        raise ValueError("Requires complete records with one raw batch per optimizer step")
    result = dict(continuous=str(args.continuous), resumed=str(args.resumed), split=args.split,
                  final_step=args.final_step, batch_count=len(batches), resumed_batch_count=len(resumed_batches),
                  batch_tensors_equal=batches[args.split:] == resumed_batches,
                  gradient_tensors="Not recorded; compares per-parameter norms and sampled parameter updates",
                  learning_rates_equal=[g["learning_rates"] for g in continuous] == [g["learning_rates"] for g in resumed],
                  parameter_grad_norms_equal=[g["parameter_grad_norms"] for g in continuous] == [g["parameter_grad_norms"] for g in resumed],
                  sampled_update_norms_equal=[g["sampled_update_l2"] for g in continuous] == [g["sampled_update_l2"] for g in resumed])
    step = f"step_{args.final_step:010d}"
    first = args.continuous / step
    second = args.resumed / step
    a, b = load_file(str(first / "model.safetensors")), load_file(str(second / "model.safetensors"))
    if a.keys() != b.keys():
        raise ValueError("Checkpoint weight keys differ")
    error, norm, count, unequal = 0., 0., 0, []
    for name, value in a.items():
        other = b[name]
        if value.dtype != other.dtype or not torch.equal(value, other):
            unequal.append(name)
        error += (value.double() - other.double()).square().sum().item()
        norm += value.double().square().sum().item()
        count += value.numel()
    metas = [json.loads((path / "meta.json").read_text()) for path in (first, second)]
    result.update(weight_elements=count, unequal_weight_tensors=unequal,
                  weights_bitwise_equal=not unequal, weight_relative_l2=(error / max(norm, 1e-30))**0.5,
                  consumed_bytes=[m["extra"]["consumed_bytes"] for m in metas],
                  saved_at_utc=[m["created_at_utc"] for m in metas])
    result["scope_verified"] = all(result[k] for k in ("batch_tensors_equal", "learning_rates_equal",
        "parameter_grad_norms_equal", "sampled_update_norms_equal", "weights_bitwise_equal")) and result["consumed_bytes"][0] == result["consumed_bytes"][1]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
