"""学習済みチェックポイントから perplexity を測る評価エントリポイント.

実行:
    python -m src.eval.run_eval --config configs/arbor.yaml --ckpt latest --max-batches 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.byte_dataset import build_byte_dataloader  # noqa: E402
from src.model.arbor import build_arbor, build_byte_lm  # noqa: E402
from src.data.patch_packer import PatchPacker  # noqa: E402
from src.train.checkpoint import CheckpointManager  # noqa: E402
from src.train.train import (  # noqa: E402
    apply_speed_settings, load_config, resolve_entropy_lm_reference,
    resolve_precision, resolve_param_dtype, evaluate_validation,
)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--ckpt", default="latest", help="'latest' | 'best' | path")
    p.add_argument("--max-batches", type=int, default=20)
    args = p.parse_args()

    cfg = load_config(args.config)
    if cfg["model"].get("entropy_model") is None:
        cfg = resolve_entropy_lm_reference(cfg, args.config)
    torch.manual_seed(cfg.get("seed", 42))
    apply_speed_settings(cfg.get("speed", {}))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compute_dtype, use_autocast = resolve_precision(cfg.get("speed", {}).get("precision", "bf16"))
    param_dtype = resolve_param_dtype(cfg.get("speed", {}).get("param_dtype"), compute_dtype)
    arbor = cfg["model"].get("arch", "arbor") == "arbor"
    with torch.device(device):  # 初期値は checkpoint で上書きするので device 上で直接作る
        model = build_arbor(cfg["model"], load_entropy_weights=False) if arbor else build_byte_lm(cfg["model"])
    model = model.to(dtype=param_dtype)

    ckpt = CheckpointManager(cfg["checkpoint"]["dir"], async_save=False)
    meta, _ = ckpt.load(args.ckpt, model, map_location=device)
    print(f"[eval] loaded {args.ckpt}: step={meta.global_step} best_loss={meta.best_loss:.4f}")

    domains = cfg.get("validation", {}).get("domains")
    if not domains:
        raise ValueError("standalone evaluation requires validation.domains; training data is not a held-out set")
    loaders = {}
    for name, spec in domains.items():
        data_cfg = dict(spec)
        data_cfg.setdefault("context_length", cfg["data"]["context_length"])
        data_cfg.setdefault("packing", "document")
        data_cfg.setdefault("micro_batch_size", cfg.get("validation", {}).get("micro_batch_size", 1))
        data_cfg.update(num_workers=0, shuffle_buffer=0, pin_memory=device.type == "cuda")
        if arbor:
            data_cfg["contiguous"] = True
        loaders[name] = build_byte_dataloader(data_cfg, split="validation")
    factory = (lambda: PatchPacker(model.cfg, model.entropy_model,
                                  chunk_len=int(cfg["data"]["context_length"]), device=device,
                                  compute_dtype=compute_dtype, use_autocast=use_autocast)) if arbor else None
    metrics = evaluate_validation(model, loaders, device, compute_dtype, use_autocast,
                                  args.max_batches, packer_factory=factory)
    print(json.dumps({"metric_definition": "raw_byte_bpb_v1", "metrics": metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
