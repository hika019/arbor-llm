"""Report real-checkpoint full/decode/prefill differences without claiming quality."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import yaml
from src.infer.generate import load_inference_model
from src.model.arbor import ArborByteGenerator
from scripts.diagnose_gradient_replay import difference
from scripts.diagnose_global_contribution import unpacked_forward


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cfg = yaml.safe_load((args.checkpoint / "config.yaml").read_text())
    cfg["model"]["global_attn_impl"] = "sdpa"
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model = load_inference_model(args.checkpoint, cfg, torch.device("cuda"), dtype=dtype, freeze_bitlinear=False)
    ids = [1] + [v + 4 for v in "日本語abc\nbyte context.".encode()] + [2, 2, 1] + [v + 4 for v in "UTF-8 の途中".encode()[:-1]]
    tensor = torch.tensor([ids], device="cuda")
    full = model(tensor).logits
    sequential = ArborByteGenerator(model)
    decoded, sequential_starts = [], []
    for token in ids:
        decoded.append(sequential.push(token).clone())
        sequential_starts.append(len(sequential.cur_patch) == 1)
    decoded = torch.stack(decoded)
    parallel = ArborByteGenerator(model)
    prefilled = parallel.prefill(ids)
    splits = {}
    for split in [1, 7, 17, len(ids) - 1]:
        generator = ArborByteGenerator(model)
        generator.prefill(ids[:split])
        actual = generator.prefill(ids[split:])
        splits[str(split)] = difference(full[0, -1].cpu(), actual.cpu())
    padded = torch.nn.functional.pad(tensor, (0, 3), value=model.cfg.pad_token_id)
    padded_logits = model(padded).logits[:, :len(ids)]
    boundaries = model.compute_patch_starts(tensor)
    cut = len(ids) - 6
    changed = tensor.clone()
    changed[:, cut:] = 80
    changed_logits = unpacked_forward(model, changed, boundaries).logits
    result = dict(checkpoint=str(args.checkpoint), dtype=args.dtype, gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, cuda=torch.version.cuda, ids=ids, patch_starts=boundaries.cpu().tolist(),
                  sequential_patch_starts=sequential_starts,
                  patch_boundary_mismatches=(boundaries[0].cpu() != torch.tensor(sequential_starts)).sum().item(),
                  prefill_last_patch_start=len(ids) - len(parallel.cur_patch),
                  full_last_patch_start=int(torch.nonzero(boundaries[0])[-1]),
                  future_intervention_cut=cut,
                  fixed_boundary_future_intervention=difference(full[:, :cut].cpu(), changed_logits[:, :cut].cpu()),
                  full_vs_decode=difference(full[0].cpu(), decoded.cpu()),
                  full_vs_prefill=difference(full[0, -1].cpu(), prefilled.cpu()),
                  full_vs_split_prefill=splits, full_vs_right_padding=difference(full.cpu(), padded_logits.cpu()),
                  decode_argmax_mismatches=(full[0].argmax(-1) != decoded.argmax(-1)).sum().item(),
                  interpretation="Finite precision measurements on a short prompt; not an all-context causality proof")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
