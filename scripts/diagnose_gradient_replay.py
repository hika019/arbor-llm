"""Controlled full-model replay diagnostic; synthetic inputs, no quality claim.

Uses existing eager STE unless --compile is explicitly selected. Does not load
or modify checkpoints, install packages, or change entropy boundary policy.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import triton
import yaml

from src.model.arbor import ArborConfig, ArborModel
from src.model.bitlinear import BitLinear
from src.train.train import resolve_entropy_lm_reference


def difference(a, b):
    a, b = a.float(), b.float()
    delta = b - a
    return dict(equal=torch.equal(a, b), max_abs=delta.abs().max().item(),
                relative_l2=(delta.norm() / a.norm().clamp_min(1e-30)).item(),
                reference_norm=a.norm().item(), actual_norm=b.norm().item())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/arbor.yaml"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bytes", type=int, default=8192)
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--no-bitnet", action="store_true")
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.output.exists():
        raise FileExistsError(args.output)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.manual_seed(42)
    cfg = resolve_entropy_lm_reference(yaml.safe_load(args.config.read_text()), args.config)
    effective = dict(cfg["model"], global_attn_impl="sdpa")
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    with torch.device("cuda"):
        model = ArborModel(ArborConfig.from_dict(effective)).to(dtype)
    if args.no_bitnet:
        # Construct identical canonical weights first: nn.Linear and BitLinear
        # have different initializers/RNG consumption. Replacing the operation
        # while retaining its Parameter isolates quantization alone.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for parent in list(model.modules()):
                for name, child in list(parent.named_children()):
                    if isinstance(child, BitLinear):
                        dense = torch.nn.Linear(child.weight.size(1), child.weight.size(0),
                                                bias=False, device="cuda", dtype=dtype)
                        dense.weight = child.weight
                        setattr(parent, name, dense)
    model.train()
    ids = torch.randint(4, 260, (1, args.bytes), device="cuda")
    count = min(model.cfg.seq_patches, args.bytes)
    weights = torch.rand(count, generator=torch.Generator().manual_seed(19), dtype=torch.float64) + .1
    lengths = 1 + ((args.bytes - count) * weights / weights.sum()).long()
    lengths[-1] += args.bytes - int(lengths.sum())
    starts = torch.zeros_like(ids, dtype=torch.bool)
    starts[0, torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)[:-1])).cuda()] = True
    labels = ids.roll(-1, 1)
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    activations = {}
    handles = []
    # Ordered execution hooks expose the first differing stage. Direct calls to
    # forward_segments bypass module hooks, so include its projection children.
    for name, module in model.named_modules():
        if args.compile:
            continue  # CPU snapshots inside hooks would split compiled graphs.
        if (name.startswith(("encoder_layers.", "global_layers.", "decoder_layers.")) and name.count(".") == 1
                or name in ("patch_query_proj", "patch_proj", "global_to_local", "global_norm")
                or name.startswith("encoder_cross_attn.0.") and name.count(".") == 2):
            def hook(_module, _inputs, output, name=name):
                if isinstance(output, torch.Tensor):
                    activations[name] = output.detach().cpu().clone()
            handles.append(module.register_forward_hook(hook))
    selected = {n: v for n, v in model.named_parameters() if (
        n.startswith(("encoder_cross_attn.", "decoder_cross_attn.", "patch_query_proj.", "patch_proj.", "global_to_local."))
        or n.startswith("global_layers.") and n.endswith("attn.wq.weight"))}
    manifest = dict(head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    dirty=subprocess.check_output(["git", "status", "--porcelain"], text=True),
                    config=effective, seed=42, dtype=args.dtype, compile=args.compile,
                    bitlinear_replaced_with_dense=args.no_bitnet,
                    tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                    float32_matmul_precision=torch.get_float32_matmul_precision(),
                    cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                    gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                    triton=triton.__version__, python=sys.version, bytes=args.bytes,
                    parameters=model.num_parameters(), synthetic=True,
                    input_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
                    lengths=lengths.tolist(), source_sha256={str(f): hashlib.sha256(f.read_bytes()).hexdigest()
                    for f in [Path(__file__), Path("src/model/arbor.py"), Path("src/model/bitlinear.py")]}, cases=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(manifest, indent=2))
    forward = torch.compile(model) if args.compile else model
    def run(backward_loss=None):
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng)
        activations.clear()
        if backward_loss is None:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                logits = forward(ids, patch_starts=starts).logits
                loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), labels.flatten())
            act = dict(activations, logits=logits.detach().cpu().clone())
        else:
            loss, act = backward_loss, {}
        loss.backward(retain_graph=backward_loss is None)
        grads = {n: v.grad.detach().cpu().clone() for n, v in selected.items() if v.grad is not None}
        return loss, act, grads
    save()
    try:
        for deterministic, impl in [(False, "reference"), (True, "reference"), (True, "chunked")]:
            torch.use_deterministic_algorithms(deterministic)
            model.cfg.cross_attn_impl = impl
            first, act, grads = run()
            same_graph, _, same_grads = run(first)
            second, repeat_act, repeat_grads = run()
            case = dict(deterministic=deterministic, implementation=impl,
                        loss=first.item(), repeated_loss=second.item(),
                        activations={n: difference(v, repeat_act[n]) for n, v in act.items()},
                        replay_gradients={n: difference(v, repeat_grads[n]) for n, v in grads.items()},
                        same_graph_gradients={n: difference(v, same_grads[n]) for n, v in grads.items()})
            if deterministic and impl == "reference":
                ref_act, ref_grads = act, grads
            if impl == "chunked":
                case["vs_deterministic_reference"] = dict(
                    activations={n: difference(v, act[n]) for n, v in ref_act.items()},
                    gradients={n: difference(v, grads[n]) for n, v in ref_grads.items()})
            manifest["cases"].append(case)
            save()
            print(json.dumps(dict(deterministic=deterministic, implementation=impl,
                                  loss=case["loss"], repeated_loss=case["repeated_loss"],
                                  first_different_activation=next((n for n, v in case["activations"].items() if not v["equal"]), None),
                                  max_replay_gradient_relative_l2=max(v["relative_l2"] for v in case["replay_gradients"].values()),
                                  max_same_graph_gradient_relative_l2=max(v["relative_l2"] for v in case["same_graph_gradients"].values()))), flush=True)
            del first, second, same_graph
        manifest["status"] = "measured"
    except Exception as exc:
        manifest.update(status="failed", error=repr(exc))
        raise
    finally:
        save()
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    main()
