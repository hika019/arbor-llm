"""Measure chunk boundary parity and restart-context differences on JA/EN/code.

Use --checkpoint for a trained ByteLM, or --tiny for a deterministic CPU fixture.
The latter verifies semantics only and is not a model quality experiment.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model.arbor import ByteLM, compute_patch_starts, _LayerKVCache  # noqa: E402
from src.data.patch_packer import ByteLMStream  # noqa: E402
from src.eval.metrics import byte_metrics  # noqa: E402


@torch.inference_mode()
def audit(lm, threshold=2.0, chunks=(1, 7, 32, 64), cached=False, repeat=1):
    results = {}
    samples = dict(ja="日本語の文脈で境界を調べる。長い文字列と短い語。",
                   en="Entropy follows conditional prediction uncertainty, with a continuous history.",
                   code="def sum_values(xs):\n    return sum(x + 1 for x in xs)\n")
    device = next(lm.parameters()).device
    for domain, text in samples.items():
        raw = list(text.encode()) * repeat
        ids = torch.tensor([[1] + [b + 4 for b in raw] + [2] + [b + 4 for b in raw]], device=device)
        full, rest = lm.boundary_entropy(ids)
        whole = compute_patch_starts(ids, "entropy", 1, None, entropy_values=full,
                                      threshold=threshold, eos_token_id=2)
        per_chunk = {}
        if cached:
            caches = [_LayerKVCache(window=lm.attention_window) for _ in lm.layers]
            values = []
            for pos in range(ids.size(1)):
                x = lm.embed(ids[:, pos:pos + 1])
                for layer, cache in zip(lm.layers, caches):
                    if lm.attention_window is not None:
                        cache.trim(max(0, lm.attention_window - 1))
                    x = layer(x, kv_cache=cache, pos_offset=pos)
                logp = lm.head(lm.norm(x)).float().log_softmax(-1)
                values.append(-(logp.exp() * logp).sum(-1))
            entropy = torch.cat(values, dim=1)
            boundaries = compute_patch_starts(ids, "entropy", 1, None, entropy_values=entropy,
                                              threshold=threshold, eos_token_id=2)
            per_chunk["cached"] = dict(boundary_mismatch_rate=float((whole != boundaries).float().mean()),
                                       max_entropy_abs_error=float((entropy - full).abs().max()))
        for size in chunks:
            stream = ByteLMStream(lm, device, torch.float32, False, False)
            state, values = None, []
            for start in range(0, ids.size(1), size):
                piece = ids[:, start:start + size]
                entropy, _, states = stream(piece, [piece.size(1)], [state])
                state = states[0]
                values.append(entropy)
            ent = torch.cat(values, dim=1)
            starts = compute_patch_starts(ids, "entropy", 1, None, entropy_values=ent,
                                          threshold=threshold, eos_token_id=2)
            per_chunk[str(size)] = dict(boundary_mismatch_rate=float((whole != starts).float().mean()),
                                        max_entropy_abs_error=float((ent - full).abs().max()))
        split = ids.size(1) // 2
        restarted, _ = lm.boundary_entropy(ids[:, split:])
        restarted_starts = compute_patch_starts(ids[:, split:], "entropy", 1, None,
                                               entropy_values=restarted, threshold=threshold, eos_token_id=2)
        # Exclude the execution row's mandatory first boundary.
        restart_rate = float((whole[:, split + 1:] != restarted_starts[:, 1:]).float().mean())
        metrics = byte_metrics(lm(ids[:, :-1]).logits, ids[:, 1:])
        results[domain] = dict(chunks=per_chunk, restart_boundary_mismatch_rate=restart_rate,
                               restart_max_entropy_abs_error=float((full[:, split:] - restarted).abs().max()),
                               raw_byte_bpb=metrics["raw_byte_bpb"],
                               near_threshold_count=int(((full - threshold).abs() < 1e-5).sum()),
                               minimum_threshold_margin=float((full - threshold).abs().min()),
                               input_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
                               input_length=ids.size(1),
                               patch_count=int(whole.sum()))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--tiny", action="store_true")
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(19)
    torch.set_num_threads(1)
    if args.tiny:
        lm = ByteLM(dict(hidden_size=32, num_heads=2, num_kv_heads=1, intermediate_size=64,
                         num_hidden_layers=2, max_bytes=512, attention_window=16)).eval()
    else:
        cfg = yaml.safe_load((args.checkpoint / "config.yaml").read_text(encoding="utf-8"))
        lm = ByteLM(cfg["model"]).eval()
        weights = load_file(str(args.checkpoint / "model.safetensors"))
        lm.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in weights.items()}, strict=True)
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    lm = lm.to(device=args.device, dtype=dtype)
    result = dict(fixture_only=args.tiny, device=args.device, dtype=str(dtype), threshold=args.threshold, torch=torch.__version__,
                  head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  cuda=torch.version.cuda, seed=19, repeat=args.repeat,
                  gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
                  checkpoint=str(args.checkpoint) if args.checkpoint else None,
                  checkpoint_creation_time="unverified", config=lm.cfg if hasattr(lm, "cfg") else (cfg["model"] if not args.tiny else None),
                  domains=audit(lm, args.threshold, cached=args.cached, repeat=args.repeat))
    if args.checkpoint:
        with (args.checkpoint / "model.safetensors").open("rb") as stream:
            result["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        result["checkpoint_meta"] = json.loads((args.checkpoint / "meta.json").read_text()) if (args.checkpoint / "meta.json").exists() else None
        result["checkpoint_creation_time"] = (result["checkpoint_meta"] or {}).get("created_at_utc") or "unverified"
    result["source_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in [Path(__file__), Path("src/model/arbor.py"), Path("src/data/patch_packer.py")]}
    body = json.dumps(result, indent=2)
    print(body)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body, encoding="utf-8")


if __name__ == "__main__":
    main()
