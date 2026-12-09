"""学習エントリポイント.

実行:
    python -m src.train.train --config configs/arbor.yaml
    python -m src.train.train --config configs/arbor.yaml --resume latest

設計方針:
- データはストリーミング (HF datasets `streaming=True` 等)。全件メモリ展開しない。
- BF16 mixed precision + Flash Attn + torch.compile + 8bit Adam で速度を稼ぐ。
- SIGINT/SIGTERM で次 step 境界に安全保存して終了 (二重押しで強制終了)。
- チェックポイントは外部 dir に safetensors + 状態一式をアトミック保存。
"""
from __future__ import annotations

import argparse
import copy
from collections import deque
from contextlib import nullcontext
import hashlib
import itertools
import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

# torch import / CUDA 初期化より前に効かせる必要がある env (env.sh と二重で保険).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# Inductor's parallel worker pool passes POSIX file descriptors to subprocesses.
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1" if os.name == "nt" else "2")
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

import torch
import torch._dynamo
import yaml

# プロジェクト root を import path に追加
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.train.checkpoint import CheckpointManager, CheckpointMeta  # noqa: E402
from src.train.grad_accum import GradAccumSchedule  # noqa: E402
from src.train.optim import build_optimizer, build_scheduler  # noqa: E402
from src.train.budget import training_budget_done  # noqa: E402
from src.train.signals import StopFlag  # noqa: E402
from src.train.throughput import ThroughputMeter  # noqa: E402
from src.model.bitlinear_tuning import (  # noqa: E402
    clear_observed_packed_tune_keys,
    make_packed_tune_checkpoint_payload,
    observed_packed_tune_keys,
    preload_packed_tune_checkpoint_payload,
)


_TIMING_ENABLED = os.environ.get("ARBOR_TIMING", "0") == "1"
_TIMING_T0 = time.perf_counter()
_TIMING_LAST = _TIMING_T0
_CUDAGRAPH_COMPILE_MODES = frozenset({"reduce-overhead", "max-autotune"})


def timing_mark(label: str, device: torch.device | None = None) -> None:
    """Print coarse wall-clock timing when ARBOR_TIMING=1."""
    global _TIMING_LAST
    if not _TIMING_ENABLED:
        return
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)
    now = time.perf_counter()
    print(
        f"[timing] {label}: +{now - _TIMING_LAST:.3f}s total={now - _TIMING_T0:.3f}s",
        flush=True,
    )
    _TIMING_LAST = now


def uses_cudagraph_compile(speed: dict) -> bool:
    """Return whether the selected torch.compile mode uses CUDA Graphs."""
    return bool(speed.get("torch_compile", True)) and str(
        speed.get("compile_mode", "default")
    ) in _CUDAGRAPH_COMPILE_MODES


def _torchrun_env(*, require_local_rank: bool = True) -> tuple[int, int, int] | None:
    """Return ``(rank, world_size, local_rank)`` for a torchrun launch.

    Treat a partially specified distributed environment as an error.  Silently
    selecting CUDA:0 in that situation makes every NCCL process contend for
    the same GPU and is considerably harder to diagnose than an early error.
    """
    values = {name: os.environ.get(name) for name in ("RANK", "WORLD_SIZE")}
    local_rank_value = os.environ.get("LOCAL_RANK")
    if not any(value is not None for value in (*values.values(), local_rank_value)):
        return None
    missing = [name for name, value in values.items() if value is None]
    if require_local_rank and local_rank_value is None:
        missing.append("LOCAL_RANK")
    if missing:
        raise RuntimeError(
            "distributed launch requires RANK, WORLD_SIZE, and LOCAL_RANK; "
            f"missing {', '.join(missing)}"
        )
    try:
        rank = int(values["RANK"])
        world_size = int(values["WORLD_SIZE"])
        # CPU/MPS distributed runs never need CUDA binding.  Preserve their
        # prior RANK/WORLD_SIZE-only behavior while keeping CUDA strict.
        local_rank = 0 if local_rank_value is None else int(local_rank_value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("RANK, WORLD_SIZE, and LOCAL_RANK must be integers") from exc
    if world_size <= 0 or not 0 <= rank < world_size or local_rank < 0:
        raise RuntimeError(
            "invalid distributed launch coordinates: "
            f"rank={rank} world_size={world_size} local_rank={local_rank}"
        )
    return rank, world_size, local_rank


def initialize_distributed() -> None:
    """Initialize the default process group when launched under torchrun."""
    launch = _torchrun_env(require_local_rank=False)
    if (launch is not None and launch[1] > 1) or (
        torch.distributed.is_available() and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    ):
        raise RuntimeError(
            "Single GPU training only: WORLD_SIZE > 1 is unsupported; "
            "gradient synchronization and data sharding are not implemented"
        )
    if launch is None:
        return
    if not torch.distributed.is_available() or torch.distributed.is_initialized():
        return
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    torch.distributed.init_process_group(backend=backend)


def _distributed_rank() -> int | None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return None


def _preflight_packed_ternary_tuning(
    base_model: torch.nn.Module,
    device: torch.device,
    cfg: dict,
) -> dict[str, float | int] | None:
    """Populate the packed-ternary tune cache on rank 0 before compile."""
    if _distributed_rank() is None:
        return None  # single process autotunes lazily as before
    speed_cfg = cfg.get("speed", {})
    if str(speed_cfg.get("bitlinear_ternary_tuning", "off")).lower() != "auto":
        return None
    from src.model.bitlinear_tuning import packed_ternary_preflight_callable

    model_cfg = cfg.get("model", {})
    micro_batch = int(speed_cfg.get("micro_batch_size", 2))
    context = int(model_cfg.get("max_bytes", 8192))
    vocab = int(model_cfg.get("vocab_size", 260))

    preflight_metrics: dict[str, float | int] | None = None

    def tune_on_rank0() -> None:
        nonlocal preflight_metrics
        if _distributed_rank() == 0:
            preflight_metrics = _run_tuning_preflight_preserving_state(
                base_model, device, micro_batch, context, vocab
            )

    packed_ternary_preflight_callable(tune_on_rank0)
    if preflight_metrics is not None:
        print(
            "[train] packed_ternary_preflight_memory "
            f"peak_allocated={preflight_metrics['peak_allocated_bytes'] / 2**30:.2f}GiB "
            f"peak_reserved={preflight_metrics['peak_reserved_bytes'] / 2**30:.2f}GiB "
            f"delta_allocated={preflight_metrics['peak_allocated_delta_bytes'] / 2**30:.2f}GiB "
            f"delta_reserved={preflight_metrics['peak_reserved_delta_bytes'] / 2**30:.2f}GiB"
        )
    # The callable intentionally returns only through rank 0; non-zero ranks
    # reload rank-0's cache inside packed_ternary_preflight_callable.
    return None


def _run_tuning_preflight_preserving_state(
    model: torch.nn.Module,
    device: torch.device,
    micro_batch: int,
    context: int,
    vocab: int,
) -> dict[str, float | int]:
    """Trigger lazy tuning without changing the subsequent training run.

    This runs before optimizer/scheduler construction, so neither has state to
    preserve yet.  We still restore every mutable model/RNG detail touched by
    the dummy backward, including non-persistent buffers and pre-existing
    gradients, rather than relying on the current Arbor implementation being
    buffer-free.
    """
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    was_training = model.training
    buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
    grads = {
        name: None if parameter.grad is None else parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
    }
    baseline_allocated = baseline_reserved = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline_allocated = torch.cuda.memory_allocated(device)
        baseline_reserved = torch.cuda.memory_reserved(device)
    try:
        model.train(True)
        input_ids = torch.randint(
            4, vocab, (micro_batch, context), device=device, dtype=torch.long
        )
        seq_patches = getattr(getattr(model, "cfg", None), "seq_patches", None)
        if seq_patches:
            step = max(1, context // int(seq_patches))
            patch_starts = torch.zeros_like(input_ids, dtype=torch.bool)
            patch_starts[:, ::step] = True
            patch_starts[:, int(seq_patches) * step:] = False
            output = model(input_ids, patch_starts)
        else:
            output = model(input_ids)
        loss = output.logits.float().mean()
        loss.backward()
        # Explicitly release the large dummy activation graph before reporting
        # peak memory and before compilation begins.  Do not empty_cache(): the
        # allocator's retained blocks are normally useful to the real step.
        del loss, output, input_ids
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_allocated = torch.cuda.max_memory_allocated(device)
            peak_reserved = torch.cuda.max_memory_reserved(device)
        else:
            peak_allocated = peak_reserved = 0
        return {
            "peak_allocated_bytes": peak_allocated,
            "peak_reserved_bytes": peak_reserved,
            "peak_allocated_delta_bytes": peak_allocated - baseline_allocated,
            "peak_reserved_delta_bytes": peak_reserved - baseline_reserved,
        }
    finally:
        current_buffers = dict(model.named_buffers())
        for name, value in buffers.items():
            # A changed/replaced buffer is a model bug worth surfacing rather
            # than silently retaining preflight state.
            if name not in current_buffers:
                raise RuntimeError(f"preflight removed model buffer {name!r}")
            current_buffers[name].copy_(value)
        for name, parameter in model.named_parameters():
            saved_grad = grads[name]
            parameter.grad = None if saved_grad is None else saved_grad
        model.train(was_training)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)


def prepare_cudagraph_gradient_buffers(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    fused_grad_accum: bool = False,
) -> tuple[int, int, int]:
    """Allocate persistent parameter.grad buffers outside graph-private memory.

    CUDA Graph Trees may reuse a first backward's private output storage on the
    next forward replay. Gradient accumulation must therefore target stable
    buffers whose addresses survive every micro-step and optimizer zeroing.

    fused_grad_accum: BitLinear / BitLinearGroup の dW を cuBLASLt beta=1 で
    param.grad へ直接足し込む (AccumulateGrad の bf16 add を省く)。group は
    member 全員の grad を 1 本の連結 buffer にし、各 member.weight.grad をその
    行 slice の view にする (GEMM 出力が連続領域である必要があるため)。
    戻り値: (確保した grad tensor 数, bytes, fused 経路に載せた BitLinear/Group 数)。
    """
    from src.model.bitlinear import BitLinear, BitLinearGroup

    allocated = 0
    allocated_bytes = 0
    fused = 0
    if fused_grad_accum:
        from src.model.bitlinear import _ternary_wgrad_backend

        if _ternary_wgrad_backend != "int8_block":
            from src.model.fp8_wgrad_lt import _load_extension

            _load_extension()  # build 失敗はここで例外 (暗黙フォールバックしない)
        groups = [m for m in model.modules() if isinstance(m, BitLinearGroup)]
        grouped: set[int] = set()
        for group in groups:
            members = group.members()
            first = members[0].weight
            buffer = torch.zeros(
                (group.out_features, group.in_features), dtype=first.dtype, device=first.device
            )
            offset = 0
            for member in members:
                rows = member.out_features
                if member.weight.grad is not None:
                    raise RuntimeError("fused grad accum: weight.grad は未設定であること")
                member.weight.grad = buffer[offset:offset + rows]
                grouped.add(id(member))
                offset += rows
            group.set_grad_accum_buffer(buffer)
            allocated += len(members)
            allocated_bytes += buffer.numel() * buffer.element_size()
            fused += 1
        for module in model.modules():
            if isinstance(module, BitLinear) and id(module) not in grouped:
                if module.weight.grad is None:
                    module.weight.grad = torch.zeros_like(
                        module.weight, memory_format=torch.preserve_format
                    )
                    allocated += 1
                    allocated_bytes += module.weight.grad.numel() * module.weight.grad.element_size()
                module.set_grad_accum_buffer(module.weight.grad)
                fused += 1
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.grad is None:
            parameter.grad = torch.zeros_like(
                parameter, memory_format=torch.preserve_format
            )
            allocated += 1
            allocated_bytes += parameter.grad.numel() * parameter.grad.element_size()
    optimizer.zero_grad(set_to_none=False)
    return allocated, allocated_bytes, fused


def verify_fused_grad_accum_buffers(model: torch.nn.Module) -> None:
    """param.grad が fused 累積 buffer から外れていない (set_to_none 等) ことを確認する."""
    from src.model.bitlinear import BitLinear, BitLinearGroup

    for module in model.modules():
        if isinstance(module, BitLinearGroup) and module._grad_accum is not None:
            offset = 0
            for member, rows in zip(module.members(), module.out_splits):
                grad = member.weight.grad
                if grad is None or grad.data_ptr() != module._grad_accum[offset:offset + rows].data_ptr():
                    raise RuntimeError(
                        "fused grad accum: BitLinearGroup member の weight.grad が累積 buffer から外れました"
                    )
                offset += rows
        elif isinstance(module, BitLinear) and module._grad_accum is not None:
            grad = module.weight.grad
            if grad is None or grad.data_ptr() != module._grad_accum.data_ptr():
                raise RuntimeError(
                    "fused grad accum: BitLinear の weight.grad が累積 buffer から外れました"
                )


# --------------------------------------------------------------- 引数 / 設定
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--resume", default=None, help="'latest' | 'best' | step | path")
    p.add_argument(
        "--init-from", default=None,
        help="checkpoint dir から重みのみ読み込んで step 0 の新規 run を開始する "
             "(optimizer/scheduler/dataloader は初期化。長コンテキスト拡張などの continued pretraining 用)",
    )
    p.add_argument("--dry-run", action="store_true", help="1 step だけ走らせて即終了")
    p.add_argument("--stop-after-raw-bytes", type=int,
                   help="Stop at cumulative raw-byte targets without changing the LR schedule (research stages)")
    p.add_argument(
        "--benchmark-steps",
        type=int,
        default=None,
        metavar="N",
        help=(
            "checkpoint/validation/sampleを実行せずoptimizer stepをN回だけ走らせる。"
            "性能A/B専用"
        ),
    )
    p.add_argument(
        "--allow-config-mismatch", action="store_true",
        help="resume 時に checkpoint の model 設定と現在の config が違っても続行する",
    )
    p.add_argument(
        "--rebase-lr-on-resume", action="store_true",
        help=(
            "resume 時に optimizer/scheduler state は復元しつつ、LR の基準値だけ "
            "現在の config の optim.lr に差し替える"
        ),
    )
    args = p.parse_args()
    if args.benchmark_steps is not None:
        if args.benchmark_steps <= 0:
            p.error("--benchmark-steps must be > 0")
        if args.dry_run:
            p.error("--benchmark-steps and --dry-run are mutually exclusive")
    return args


def scale_and_clip_grads_(params, scale: torch.Tensor, max_norm: float | None) -> torch.Tensor | None:
    """勾配を scale 倍してから max_norm で clip する (乗算は 1 回)."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    coef = scale
    if max_norm:
        norm = torch.nn.utils.get_total_norm(grads) * scale
        coef = scale * (max_norm / (norm + 1e-6)).clamp(max=1.0)
    torch._foreach_mul_(grads, coef.to(grads[0].device))
    return norm if max_norm else None


def training_length(optim_cfg: dict) -> tuple[int | None, int | None]:
    """(total_bytes, total_steps)。どちらか一方だけを指定する (total_bytes は実際に消費した byte 数)."""
    total_bytes, total_steps = optim_cfg.get("total_bytes"), optim_cfg.get("total_steps")
    if (total_bytes is None) == (total_steps is None):
        raise ValueError("optim.total_bytes と optim.total_steps はどちらか一方だけ指定する")
    return (int(total_bytes), None) if total_bytes is not None else (None, int(total_steps))


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_entropy_lm_reference(cfg: dict, arbor_config_path: Path) -> dict:
    """entropy mode の ByteLM 構成を entropy_lm.yaml から一元的に取り込む。

    Arbor 側に同じ model 定義を複製しない。inline ``model.entropy_model`` と参照を
    同時指定した場合は、どちらを採用するか曖昧なのでエラーにする。
    """
    resolved = copy.deepcopy(cfg)
    model_cfg = resolved.get("model", {})
    if model_cfg.get("arch", "arbor") != "arbor":
        return resolved
    if model_cfg.get("patching_mode", "static") not in ("entropy", "entropy_char"):
        return resolved

    reference = resolved.get("entropy_lm_config")
    if not reference:
        raise ValueError(
            "model.patching_mode=entropy には top-level entropy_lm_config が必要です"
        )
    if model_cfg.get("entropy_model") is not None:
        raise ValueError(
            "entropy_lm_config と model.entropy_model の二重管理は禁止です。"
            "entropy_lm_config だけを指定してください"
        )

    reference_path = Path(reference)
    if not reference_path.is_absolute():
        reference_path = arbor_config_path.resolve().parent / reference_path
    entropy_cfg = load_config(reference_path)
    entropy_model_cfg = copy.deepcopy(entropy_cfg.get("model", {}))
    if entropy_model_cfg.get("arch") != "byte_lm":
        raise ValueError(
            f"entropy_lm_config の model.arch は byte_lm 必須: {reference_path}"
        )
    entropy_model_cfg.pop("arch")
    model_cfg["entropy_model"] = entropy_model_cfg

    if not model_cfg.get("entropy_model_ckpt"):
        checkpoint_dir = entropy_cfg.get("checkpoint", {}).get("dir")
        if not checkpoint_dir:
            raise ValueError(
                f"entropy_lm_config に checkpoint.dir がありません: {reference_path}"
            )
        model_cfg["entropy_model_ckpt"] = str(Path(checkpoint_dir) / "latest")
    print(
        "[train] entropy model config loaded from "
        f"{reference_path} ckpt={model_cfg['entropy_model_ckpt']}"
    )
    return resolved


def resolve_config_for_run(
    cfg: dict, config_path: Path, *, allow_saved_inline: bool = False,
) -> dict:
    """Load/resolve entropy LM config, allowing self-contained saved checkpoint configs."""
    model_cfg = cfg.get("model", {})
    if (
        model_cfg.get("arch", "arbor") == "arbor"
        and model_cfg.get("patching_mode", "static") in ("entropy", "entropy_char")
        and model_cfg.get("entropy_model") is not None
    ):
        is_saved_ckpt_cfg = (config_path.resolve().parent / "meta.json").is_file()
        if not cfg.get("entropy_lm_config") and (allow_saved_inline or is_saved_ckpt_cfg):
            return copy.deepcopy(cfg)
        if cfg.get("entropy_lm_config") and is_saved_ckpt_cfg:
            resolved = copy.deepcopy(cfg)
            resolved["entropy_lm_config_resolved"] = resolved.pop("entropy_lm_config")
            return resolved
    return resolve_entropy_lm_reference(cfg, config_path)


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(yaml.safe_dump(cfg, sort_keys=True).encode()).hexdigest()[:12]


def entropy_patching_metadata(model: torch.nn.Module, compute_dtype: torch.dtype) -> dict | None:
    """Fingerprint the weights actually used, after init/resume and dtype conversion."""
    entropy_model = getattr(model, "entropy_model", None)
    if entropy_model is None:
        return None
    digest = hashlib.sha256()
    for name, tensor in sorted(entropy_model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    cfg = model.cfg
    return {
        "weight_sha256": digest.hexdigest(),
        "compute_dtype": str(compute_dtype),
        "mode": cfg.patching_mode,
        "threshold": cfg.entropy_threshold,
        "min_patch_len": cfg.min_patch_len,
        "max_patch_len": cfg.max_patch_len,
        "entropy_char_rest": cfg.entropy_char_rest,
        "entropy_model": cfg.entropy_model,
        "eos_token_id": cfg.eos_token_id,
        "pad_token_id": cfg.pad_token_id,
        "context_policy": "source_lane_continuous_including_eos",
        "physical_patch_limit": cfg.max_bytes,
    }


def _git_output(args: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def git_metadata(repo_root: Path) -> dict[str, object]:
    status = _git_output(["status", "--porcelain=v1"], repo_root)
    return {
        "sha": _git_output(["rev-parse", "HEAD"], repo_root),
        "branch": _git_output(["rev-parse", "--abbrev-ref", "HEAD"], repo_root),
        "dirty": None if status is None else bool(status),
        "status_porcelain": status.splitlines() if status else [],
    }


def run_metadata(args: argparse.Namespace, device: torch.device) -> dict[str, object]:
    return {
        "argv": list(sys.argv),
        "config_path": str(args.config),
        "resume": args.resume,
        "dry_run": bool(args.dry_run),
        "benchmark_steps": args.benchmark_steps,
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
    }


def should_restore_dataloader_state(saved_data_cfg: dict | None, current_data_cfg: dict) -> bool:
    """Return whether checkpoint dataloader state is compatible with current data config."""
    return saved_data_cfg is None or saved_data_cfg == current_data_cfg


def rebase_scheduler_lr(
    optimizer: torch.optim.Optimizer,
    scheduler: object,
    base_lr: float,
) -> list[float]:
    """Keep resume progress but change the scheduler's base LR.

    Loading a checkpoint restores both optimizer param group LR and LambdaLR
    base_lrs from the checkpoint. This helper is for intentional mid-run LR
    changes: Adam moments/scheduler step are preserved, but the peak/base LR is
    replaced by the current config value.
    """
    if base_lr <= 0:
        raise ValueError(f"optim.lr must be positive: {base_lr}")
    groups = optimizer.param_groups
    for group in groups:
        group["initial_lr"] = base_lr

    if hasattr(scheduler, "base_lrs"):
        scheduler.base_lrs = [base_lr for _ in groups]

    last_epoch = int(getattr(scheduler, "last_epoch", 0))
    lr_lambdas = getattr(scheduler, "lr_lambdas", None)
    if lr_lambdas is not None:
        lrs = [base_lr * float(fn(last_epoch)) for fn in lr_lambdas]
        if len(lrs) == 1 and len(groups) > 1:
            lrs = lrs * len(groups)
    else:
        lrs = [base_lr for _ in groups]
    if len(lrs) != len(groups):
        raise ValueError(
            f"scheduler LR count mismatch: lrs={len(lrs)} param_groups={len(groups)}"
        )

    for group, lr in zip(groups, lrs):
        group["lr"] = lr
    if hasattr(scheduler, "_last_lr"):
        scheduler._last_lr = list(lrs)
    if hasattr(scheduler, "_apply_weight_decay"):
        scheduler._apply_weight_decay()
    return lrs


@torch.no_grad()
def evaluate_validation(
    model: torch.nn.Module,
    loaders: dict[str, object],
    device: torch.device,
    compute_dtype: torch.dtype,
    use_autocast: bool,
    max_batches: int,
    batch_cache: dict[str, list[dict[str, torch.Tensor]]] | None = None,
    packer_factory: Callable[[], Any] | None = None,
) -> dict[str, float]:
    """Return domain bits-per-byte plus ``mean_bpb`` for configured loaders.

    ``batch_cache`` を渡すと、各 domain の batch を初回評価時に CPU 側へ保持し
    以降はそれを再利用する。streaming loader は iter() の度に HF Hub から
    ストリームを開き直して skip_samples 分を読み飛ばすため、キャッシュ無しだと
    validation の度に数十秒〜数分のダウンロードが走り、かつ評価データが
    呼び出し毎にぶれる。

    ``packer_factory`` (Arbor) を渡すと、読んだ chunk を学習と同じく patch 数固定の系列に
    詰めて評価する。読んだ byte は全部評価するので、区切り方が違う run でも同じ byte の bpb になる。
    """
    was_training = model.training
    model.eval()
    results: dict[str, float] = {}
    from src.eval.metrics import byte_metrics, finalize_byte_metrics
    totals = dict(raw_byte_nll=0.0, raw_byte_count=0.0, objective_nll=0.0, objective_count=0.0)
    amp_context = (
        torch.autocast(device_type=device.type, dtype=compute_dtype)
        if use_autocast
        else nullcontext()
    )
    try:
        domain_bpbs: list[float] = []
        for domain, loader in loaders.items():
            if batch_cache is not None and domain in batch_cache:
                batches: list[dict[str, torch.Tensor]] = batch_cache[domain]
            else:
                batches = []
                iterator = iter(loader)
                for _ in range(max_batches):
                    try:
                        batches.append(next(iterator))
                    except StopIteration:
                        break
                if hasattr(loader, "shutdown_workers"):
                    loader.shutdown_workers()
                if packer_factory is not None:
                    packer = packer_factory()
                    packer.set_source(iter(batches))
                    rows = int(batches[0]["input_ids"].size(0)) if batches else 1
                    packed = []
                    try:
                        while True:
                            packed.append(packer.next_batch(rows))
                    except StopIteration:
                        pass
                    packer.flush()
                    batches = packed + list(packer.drain(rows))
                if batch_cache is not None:
                    batch_cache[domain] = batches
            domain_sums = {k: 0.0 for k in totals}
            model_cfg = getattr(model, "cfg", None)
            eos_id = int(getattr(model_cfg, "eos_token_id", 2))
            for batch in batches:
                inputs = batch["input_ids"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                model_args = (inputs,)
                if "patch_starts" in batch:
                    model_args += (batch["patch_starts"].to(device, non_blocking=True),)
                valid = labels != -100
                n_valid = int(valid.sum().item())
                if n_valid == 0:
                    continue
                with amp_context:
                    out = model(*model_args)
                    metrics = byte_metrics(out.logits, labels, inputs=inputs,
                                           patch_starts=model_args[1] if len(model_args) > 1 else None,
                                           eos_token_id=eos_id)
                for key, value in metrics.items():
                    if key.endswith(("_nll", "_count")):
                        domain_sums[key] = domain_sums.get(key, 0.0) + value
            finalized = finalize_byte_metrics(domain_sums)
            for key, value in finalized.items():
                results[f"{domain}_{key}"] = value
            # Existing bpb keys now mean raw bytes. Old objective is explicit.
            if domain_sums["raw_byte_count"]:
                results[f"{domain}_bpb"] = finalized["raw_byte_bpb"]
                domain_bpbs.append(finalized["raw_byte_bpb"])
            for key, value in domain_sums.items():
                totals[key] = totals.get(key, 0.0) + value
        aggregate = finalize_byte_metrics(totals)
        results.update({f"mean_{k}": v for k, v in aggregate.items()})
        if "raw_byte_bpb" in aggregate:
            results["mean_bpb"] = aggregate["raw_byte_bpb"]
        if domain_bpbs:
            results["macro_mean_bpb"] = sum(domain_bpbs) / len(domain_bpbs)
        return results
    finally:
        if was_training:
            model.train()


class CudaBatchPrefetcher:
    """Move the next CPU batch to CUDA on a side stream while the current step runs."""

    def __init__(
        self, source_iter, device: torch.device, initial_batch: dict | None = None,
        cpu_keys: tuple[str, ...] = (),
    ):
        if device.type != "cuda":
            raise ValueError("CudaBatchPrefetcher requires a CUDA device")
        self.source_iter = source_iter
        self.device = device
        self.cpu_keys = frozenset(cpu_keys)  # host で読む値 (GPU に送ると読むたびに同期する)
        self.stream = torch.cuda.Stream(device=device)
        self.next_batch: dict[str, torch.Tensor] | None = None
        if initial_batch is None:
            timing_mark("cuda_prefetcher_preload_start")
            self._preload()
            timing_mark("cuda_prefetcher_preload_done", device)
        else:
            timing_mark("cuda_prefetcher_stage_resume_batch_start")
            self._stage(initial_batch)
            timing_mark("cuda_prefetcher_stage_resume_batch_done", device)

    def __iter__(self):
        return self

    def __next__(self) -> dict[str, torch.Tensor]:
        if self.next_batch is None:
            raise StopIteration
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        batch = self.next_batch
        for value in batch.values():
            if torch.is_tensor(value) and value.is_cuda:
                value.record_stream(torch.cuda.current_stream(self.device))
        self._preload()
        return batch

    def _preload(self) -> None:
        try:
            batch = next(self.source_iter)
        except StopIteration:
            self.next_batch = None
            return
        self._stage(batch)

    def _stage(self, batch: dict) -> None:
        with torch.cuda.stream(self.stream):
            self.next_batch = {
                key: value.to(self.device, non_blocking=True)
                if torch.is_tensor(value) and key not in self.cpu_keys else value
                for key, value in batch.items()
            }

    def state_dict(self) -> dict | None:
        if self.next_batch is None:
            return None
        self.stream.synchronize()
        return {
            key: value.detach().cpu() if torch.is_tensor(value) else value
            for key, value in self.next_batch.items()
        }

    def close(self) -> None:
        self.stream.synchronize()
        self.next_batch = None
        self.source_iter = None


class ThreadedBatchPrefetcher:
    """DataLoader からの batch 取り出し (CPU 側の document packing) を別スレッドへ逃がす。

    num_workers=0 (正確 resume のための単一プロセス) だと packing が学習ループと
    直列になり、実測で step あたり ~235ms (=4%強) GPU を遊ばせていた。worker
    thread が最大 ``depth`` 個先読みして深さ付き queue に積む。

    正確 resume の要件: checkpoint には「loader の state_dict」と「読み出し済みで
    未消費の batch 列」が同一瞬間のペアで入らなければならない (ずれると batch の
    重複/欠落が起きる)。そのため worker の next() と state_dict() を同じ lock で
    排他する。未消費分は ``state_dict()`` が返す pending として checkpoint に保存し、
    resume 時は ``initial_batches`` で先に replay する。
    """

    def __init__(self, loader, depth: int = 3, initial_batches: list[dict] | None = None):
        self.loader = loader
        self.depth = max(1, int(depth))
        self._source = iter(loader)
        self._replay = deque(initial_batches or [])
        self._buf: deque = deque()
        self._cond = threading.Condition()
        self._stop = False
        self._exhausted = False
        self._exc: BaseException | None = None
        self._thread = threading.Thread(
            target=self._worker, daemon=True, name="cpu-batch-prefetch"
        )
        self._thread.start()

    def _worker(self) -> None:
        while True:
            with self._cond:
                while len(self._buf) >= self.depth and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                try:
                    batch = next(self._source)
                except StopIteration:
                    self._exhausted = True
                    self._cond.notify_all()
                    return
                except BaseException as exc:  # noqa: BLE001 - 消費側で再送出
                    self._exc = exc
                    self._cond.notify_all()
                    return
                self._buf.append(batch)
                self._cond.notify_all()

    def __iter__(self):
        return self

    def __next__(self) -> dict:
        if self._replay:
            return self._replay.popleft()
        with self._cond:
            while not self._buf and not self._exhausted and self._exc is None:
                self._cond.wait()
            # 先読み済みの正常 batch を先に消費し、例外は発生位置で送出する
            if self._buf:
                batch = self._buf.popleft()
                self._cond.notify_all()
                return batch
            if self._exc is not None:
                raise self._exc
            raise StopIteration

    def state_dict(self) -> tuple[dict | None, list[dict]]:
        """(loader state, 未消費 batch 列) を同一瞬間のペアで返す。"""
        with self._cond:
            state = self.loader.state_dict() if hasattr(self.loader, "state_dict") else None
            pending = list(self._replay) + list(self._buf)
            return state, pending

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        # HF streaming が network 待ちで固まっている場合に永久 join しない。
        # daemon thread なので取り残してもプロセス終了は阻害しない。
        self._thread.join(timeout=10.0)


# ---------------------------------------------------------- グローバル最適化
def apply_speed_settings(speed: dict) -> None:
    """学習開始前に効かせるスループット系の設定をまとめて適用."""
    if speed.get("tf32_matmul", False):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if speed.get("cudnn_benchmark", False):
        torch.backends.cudnn.benchmark = True


def pick_device(requested: str = "auto") -> torch.device:
    """実行 device を選ぶ。明示指定時は利用不能でも別 device へ落とさない。"""
    normalized = requested.lower()
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "speed.device=cuda を指定したが CUDA は利用できません。"
                "CPU/MPS への暗黙フォールバックは行いません"
            )
        return _bind_torchrun_cuda_device()
    if normalized == "mps":
        if not torch.backends.mps.is_available():
            reason = (
                "PyTorch が MPS 対応でビルドされていません"
                if not torch.backends.mps.is_built()
                else "この macOS / Apple Silicon 環境で MPS を初期化できません"
            )
            raise RuntimeError(
                f"speed.device=mps を指定したが MPS は利用できません: {reason}。"
                "CPU/CUDA への暗黙フォールバックは行いません"
            )
        return torch.device("mps")
    if normalized == "cpu":
        return torch.device("cpu")
    if normalized != "auto":
        raise ValueError(f"unknown speed.device: {requested}")
    if torch.cuda.is_available():
        return _bind_torchrun_cuda_device()
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _bind_torchrun_cuda_device() -> torch.device:
    """Bind a torchrun CUDA process to its LOCAL_RANK before NCCL starts."""
    launch = _torchrun_env()
    if launch is None:
        return torch.device("cuda")
    _, _, local_rank = launch
    device_count = torch.cuda.device_count()
    if local_rank >= device_count:
        raise RuntimeError(
            "LOCAL_RANK selects an unavailable CUDA device: "
            f"local_rank={local_rank} visible_cuda_devices={device_count}"
        )
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)


_BITLINEAR_COMPUTE_MODES = frozenset({"off", "bwd", "full", "int8", "ternary"})


def _normalize_bitlinear_compute_value(value: Any) -> str:
    """Apply the legacy ``bitlinear_fp8`` YAML/native-value normalization.

    PyYAML parses an unquoted ``off`` as boolean ``False``, so False and None
    both mean the explicit ``off`` mode rather than an absent key.
    """
    if value in (None, False):
        return "off"
    mode = str(value).lower()
    if mode == "native":
        mode = "int8"
    return mode


def resolve_bitlinear_compute_mode(speed_cfg: dict) -> str:
    """Return the canonical ``speed.bitlinear_compute_mode`` value.

    The legacy ``speed.bitlinear_fp8`` key remains accepted for compatibility.
    When both keys are present they must resolve to the same mode; conflicting
    dual specification is rejected instead of silently picking one.
    """
    has_legacy = "bitlinear_fp8" in speed_cfg
    has_canonical = "bitlinear_compute_mode" in speed_cfg
    legacy_raw = speed_cfg.get("bitlinear_fp8")
    canonical_raw = speed_cfg.get("bitlinear_compute_mode")
    legacy = (
        None
        if not has_legacy
        else _normalize_bitlinear_compute_value(legacy_raw)
    )
    canonical = (
        None
        if not has_canonical
        else _normalize_bitlinear_compute_value(canonical_raw)
    )
    if canonical is not None and legacy is not None and canonical != legacy:
        raise ValueError(
            "conflicting speed.bitlinear_compute_mode="
            f"{canonical!r} and speed.bitlinear_fp8={legacy!r}; "
            "remove the legacy key or make them equal"
        )
    mode = canonical if canonical is not None else (legacy if legacy is not None else "off")
    if mode not in _BITLINEAR_COMPUTE_MODES:
        raise ValueError(
            f"unknown speed.bitlinear_compute_mode: {mode!r} "
            "(choices: off | bwd | full | int8 | ternary; auto/fallbackは禁止)"
        )
    return mode


def adapt_config_for_device(cfg: dict, device: torch.device) -> dict:
    """config を device の実行制約に照らして検証し、表記を正規化した copy を返す。"""
    resolved = copy.deepcopy(cfg)
    model_cfg = resolved.setdefault("model", {})
    speed_cfg = resolved.setdefault("speed", {})
    if "autocast" in speed_cfg:
        raise ValueError("speed.autocast は廃止。config から削除する")
    attn_impl = str(model_cfg.get("global_attn_impl", "sdpa")).lower()
    if attn_impl not in {"sdpa", "flex"}:
        raise ValueError(
            f"unknown model.global_attn_impl: {attn_impl!r} "
            "(choices: sdpa | flex; auto/fallbackは禁止)"
        )
    if attn_impl == "flex" and device.type != "cuda":
        raise ValueError(
            "model.global_attn_impl=flex はCUDA専用です。"
            "暗黙フォールバックは行わないため、sdpaを明示してください"
        )
    if attn_impl == "flex" and not speed_cfg.get("torch_compile", True):
        raise ValueError(
            "model.global_attn_impl=flex には speed.torch_compile=true が必要です。"
            "暗黙フォールバックは行いません"
        )
    fp8_mode = resolve_bitlinear_compute_mode(speed_cfg)
    if "bitlinear_compute_mode" in speed_cfg or "bitlinear_fp8" in speed_cfg:
        speed_cfg["bitlinear_compute_mode"] = fp8_mode
    if fp8_mode != "off" and device.type != "cuda":
        raise ValueError(
            f"speed.bitlinear_compute_mode={fp8_mode} はCUDA専用です。"
            "暗黙フォールバックは行わないため、offを明示してください"
        )
    int8_backend = str(speed_cfg.get("bitlinear_int8_backend", "auto")).lower()
    if int8_backend not in {"auto", "int_mm", "triton"}:
        raise ValueError(
            f"unknown speed.bitlinear_int8_backend: {int8_backend!r} "
            "(choices: auto | int_mm | triton)"
        )
    ternary_backend = str(
        speed_cfg.get("bitlinear_ternary_backend", "dot_current")
    ).lower().replace("-", "_")
    if ternary_backend in {"tl_dot", "tensor_core", "optimized"}:
        ternary_backend = "dot"
        speed_cfg["bitlinear_ternary_backend"] = "dot"
    if ternary_backend in {"current", "legacy"}:
        ternary_backend = "dot_current"
        speed_cfg["bitlinear_ternary_backend"] = "dot_current"
    if ternary_backend in {"kmajor", "k_major", "packed_kmajor_current"}:
        ternary_backend = "kmajor_current"
        speed_cfg["bitlinear_ternary_backend"] = "kmajor_current"
    if ternary_backend in {
        "kmajor_single",
        "k_major_single_dot",
        "single_dot",
        "decode_v2",
        "packed_kmajor_single_dot",
    }:
        ternary_backend = "kmajor_single_dot"
        speed_cfg["bitlinear_ternary_backend"] = "kmajor_single_dot"
    if ternary_backend not in {
        "dot",
        "dot_current",
        "kmajor_current",
        "kmajor_single_dot",
    }:
        raise ValueError(
            f"unknown speed.bitlinear_ternary_backend: {ternary_backend!r} "
            "(choices: dot | dot_current | kmajor_current | kmajor_single_dot)"
        )
    ternary_tuning_raw = speed_cfg.get("bitlinear_ternary_tuning", "off")
    if ternary_tuning_raw in (None, False):
        ternary_tuning_raw = "off"
    ternary_tuning = str(ternary_tuning_raw).lower().replace("-", "_")
    if ternary_tuning not in {"auto", "fixed", "off"}:
        raise ValueError(
            f"unknown speed.bitlinear_ternary_tuning: {ternary_tuning!r} "
            "(choices: auto | fixed | off)"
        )
    if "bitlinear_ternary_tuning" in speed_cfg:
        speed_cfg["bitlinear_ternary_tuning"] = ternary_tuning
    fixed_tile = speed_cfg.get("bitlinear_ternary_fixed_tile")
    if ternary_tuning == "fixed" and fixed_tile is None:
        raise ValueError(
            "speed.bitlinear_ternary_tuning=fixed requires "
            "speed.bitlinear_ternary_fixed_tile"
        )
    if fixed_tile is not None:
        from src.model.bitlinear_tuning import parse_packed_launch_config

        try:
            parse_packed_launch_config(fixed_tile)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"invalid speed.bitlinear_ternary_fixed_tile: {fixed_tile!r}"
            ) from exc
    execution_default = (
        "legacy_raw"
        if ternary_backend == "dot_current" and ternary_tuning == "off"
        else "custom_op"
    )
    ternary_execution = str(
        speed_cfg.get("bitlinear_ternary_execution", execution_default)
    ).lower().replace("-", "_")
    if ternary_execution not in {
        "custom_op",
        "raw",
        "raw_plan",
        "legacy_raw",
        "legacy_custom_op",
    }:
        raise ValueError(
            f"unknown speed.bitlinear_ternary_execution: {ternary_execution!r} "
            "(choices: custom_op | raw | raw_plan | legacy_raw | "
            "legacy_custom_op)"
        )
    if ternary_execution == "raw" and ternary_tuning != "fixed":
        raise ValueError(
            "speed.bitlinear_ternary_execution=raw currently requires "
            "speed.bitlinear_ternary_tuning=fixed"
        )
    if ternary_execution == "raw_plan" and not bool(
        speed_cfg.get("bitlinear_ternary_tuning_cache", True)
    ):
        raise ValueError("speed.bitlinear_ternary_execution=raw_plan requires cache")
    if ternary_execution == "raw_plan" and ternary_tuning != "auto":
        raise ValueError(
            "speed.bitlinear_ternary_execution=raw_plan requires "
            "speed.bitlinear_ternary_tuning=auto"
        )
    if (
        ternary_execution in {"legacy_raw", "legacy_custom_op"}
        and ternary_backend != "dot_current"
    ):
        raise ValueError(
            f"speed.bitlinear_ternary_execution={ternary_execution} requires "
            "speed.bitlinear_ternary_backend=dot_current"
        )
    if (
        ternary_execution in {"legacy_raw", "legacy_custom_op"}
        and ternary_tuning != "off"
    ):
        raise ValueError(
            f"speed.bitlinear_ternary_execution={ternary_execution} requires "
            "speed.bitlinear_ternary_tuning=off"
        )
    if "bitlinear_ternary_execution" in speed_cfg:
        speed_cfg["bitlinear_ternary_execution"] = ternary_execution
    tuning_warmup = int(speed_cfg.get("bitlinear_ternary_tuning_warmup", 10))
    tuning_iters = int(speed_cfg.get("bitlinear_ternary_tuning_iters", 30))
    if tuning_warmup < 0 or tuning_iters <= 0:
        raise ValueError(
            "speed.bitlinear_ternary_tuning_warmup must be >=0 and "
            "speed.bitlinear_ternary_tuning_iters must be >0"
        )
    ternary_wgrad_backend = str(
        speed_cfg.get("bitlinear_ternary_wgrad_backend", "int8_block")
    ).lower().replace("-", "_")
    if ternary_wgrad_backend not in {"int8_block", "fp8"}:
        raise ValueError(
            "unknown speed.bitlinear_ternary_wgrad_backend: "
            f"{ternary_wgrad_backend!r} (choices: int8_block | fp8)"
        )
    return resolved


def resolve_precision(name: str) -> tuple[torch.dtype, bool]:
    normalized = name.lower()
    if normalized in ("bf16", "bfloat16"):
        return torch.bfloat16, True
    if normalized in ("fp16", "float16"):
        return torch.float16, True
    if normalized in ("fp32", "float32"):
        return torch.float32, False
    if normalized in ("bf8", "float8_e5m2"):
        # bf8 は 8bit float だが、rms_norm / add / SDPA など forward の主要 op に
        # float8 の eager カーネルが無いため、compute dtype には使えない。黙って
        # 別精度に落とさず、8bit にしたい用途 (optimizer state) を明示案内する。
        raise ValueError(
            "speed.precision=bf8 は非対応です: PyTorch eager に float8 の "
            "rms_norm/elementwise/SDPA カーネルが無く、BitNet forward を計算できません。"
            "計算精度は bf16 | fp16 | fp32 から選び、8bit にしたい場合は "
            "optim.state_precision: bf8 (optimizer state) を使ってください"
        )
    raise ValueError(f"unknown speed.precision: {name} (choices: bf16 | fp16 | fp32)")


def resolve_param_dtype(name: str | None, compute_dtype: torch.dtype) -> torch.dtype:
    """speed.param_dtype (parameter の保持 dtype)。未指定は計算 dtype と同じ (純 bf16 学習).

    fp32 を指定すると parameter と optimizer の更新は fp32、forward/backward は autocast で
    計算 dtype (bf16) になる (BLT の ByteLM と同じ mixed precision)。計算より低い精度での保持は不可。
    """
    if name is None:
        return compute_dtype
    table = {"fp32": torch.float32, "float32": torch.float32,
             "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
             "fp16": torch.float16, "float16": torch.float16}
    key = str(name).lower()
    if key not in table:
        raise ValueError(f"unknown speed.param_dtype: {name} (choices: fp32 | bf16 | fp16)")
    param_dtype = table[key]
    if param_dtype != compute_dtype and param_dtype != torch.float32:
        raise ValueError(
            f"speed.param_dtype={name} は speed.precision と同じか fp32 のみ (計算より低精度では保持しない)"
        )
    return param_dtype


def byte_kind_loss_stats(
    losses: torch.Tensor,
    labels: torch.Tensor,
    *,
    cpu: bool = True,
) -> dict[str, float | torch.Tensor]:
    """Return count/loss sums for UTF-8 byte classes from unreduced CE losses.

    boolean インデックス (`losses[mask]`) や `.any()` は出力形状/値がデータ依存の
    ため device→host 同期を強制する。micro-batch 毎に呼ばれる関数なので、同期が
    入ると CPU の先行が毎回リセットされ GPU に launch gap が積もる (profiler 実測で
    cudaStreamSynchronize 9回/micro の主犯だった)。マスク乗算 + sum のみ:
    cpu=False では同期ゼロで tensor を返す。
    """
    flat_losses = losses.reshape(-1).detach().float()
    flat_labels = labels.reshape(-1)
    valid = flat_labels != -100
    byte_values = flat_labels - 4
    masks = {
        "ascii": valid & (byte_values >= 0) & (byte_values < 0x80),
        "utf8_cont": valid & (byte_values >= 0x80) & (byte_values <= 0xBF),
        "utf8_lead": valid & (byte_values >= 0xC0) & (byte_values <= 0xF7),
        "other": valid & ((byte_values >= 0xF8) | (byte_values < 0)),
    }
    out: dict[str, float | torch.Tensor] = {}
    for name, mask in masks.items():
        count = mask.sum()
        loss_sum = (flat_losses * mask).sum()
        if cpu:
            count_f = float(count.cpu())
            if count_f == 0.0:
                continue
            out[f"{name}_count"] = count_f
            out[f"{name}_loss_sum"] = float(loss_sum.cpu())
        else:
            out[f"{name}_count"] = count.detach()
            out[f"{name}_loss_sum"] = loss_sum.detach()
    return out


def apply_compile_settings(
    model: torch.nn.Module, speed: dict, device: torch.device
) -> torch.nn.Module:
    """Apply torch.compile according to speed config and return the trainable model."""
    # Arbor v2 は静的 patching で形状固定なので compile が素直に効く (既定 ON)
    if not speed.get("torch_compile", True):
        print("[train] torch_compile=OFF")
        return model
    mode = speed.get("compile_mode", "default")
    # torch.compile は Inductor→(CUDA|CPU) 前提。MPS backend は codegen が不安定で
    # 落ちる/遅い。compile は結果を変えない速度最適化なので、非 CUDA では
    # semantic を変えずに OFF にする (別 optimizer/精度への置換とは異なる)。
    if device.type != "cuda":
        print(f"[train] torch_compile=OFF (device={device.type}: CUDA 以外は非対応)")
        return model
    if uses_cudagraph_compile(speed) and not hasattr(
        torch.compiler, "cudagraph_mark_step_begin"
    ):
        raise RuntimeError(
            f"speed.compile_mode={mode} requires "
            "torch.compiler.cudagraph_mark_step_begin()"
        )
    # torch 2.5 では compile × gradient_checkpointing の併用で最初の backward
    # から loss が NaN になる (1B/小モデル・窓/密マスク・モデル全体/層単位
    # compile の全組合せで再現を確認済み)。黙って走らせると run 全体が無駄に
    # なるので起動時に弾く。
    cfg_obj = getattr(model, "cfg", None)
    uses_ckpt = bool(
        cfg_obj.get("gradient_checkpointing", False) if isinstance(cfg_obj, dict)
        else getattr(cfg_obj, "gradient_checkpointing", False)
    )
    if uses_ckpt:
        raise ValueError(
            "speed.torch_compile と model.gradient_checkpointing の併用は不可 "
            "(torch 2.5 で backward が NaN になる実測バグ)。compile を切るか "
            "micro_batch_size を下げて gradient_checkpointing を外すこと"
        )
    print(
        f"[train] torch_compile=ON mode={mode} "
        f"compile_threads={os.environ.get('TORCHINDUCTOR_COMPILE_THREADS')}"
    )
    # byte_buckets で入力長が数通りあるので、長さごとに静的なグラフにする
    return torch.compile(model, mode=mode, dynamic=False)


def build_validation_model(
    base_model: torch.nn.Module,
    validation_cfg: dict,
    device: torch.device,
) -> torch.nn.Module:
    """Build a validation-only wrapper sharing parameters with ``base_model``.

    Training用compiled wrapperをvalidationへ流用するとtrain/evalで別graphが同じ
    compile policyに混在する。既定は安定性優先のeager。明示した場合だけtrainingと
    独立したcompile modeで別wrapperを作る。
    """
    if not validation_cfg.get("enabled", False):
        return base_model
    if not validation_cfg.get("torch_compile", False):
        print("[val] model=eager (training compiled wrapperとは分離)")
        return base_model
    if device.type != "cuda":
        print(f"[val] torch_compile=OFF (device={device.type}: CUDA 以外は非対応)")
        return base_model
    mode = str(validation_cfg.get("compile_mode", "default"))
    allowed = {
        "default",
        "lite",
        "reduce-overhead",
        "max-autotune-no-cudagraphs",
        "max-autotune",
    }
    if mode not in allowed:
        raise ValueError(
            f"unknown validation.compile_mode: {mode!r} "
            f"(choices: {sorted(allowed)})"
        )
    print(f"[val] model=compiled mode={mode} (training wrapperとは分離)")
    return torch.compile(base_model, mode=mode)


# ------------------------------------------------------------------- main
def configure_training_bitnet(base_model, device, cfg):
    """Apply requested low-bit execution; initialization errors must be visible."""
    preflight_tune_keys = None
    from src.model.bitlinear import (
        configure_bitlinear_ternary_tuning,
        configure_bitlinear_training_cache,
        install_arbor_projection_fusions,
        refresh_bitlinear_training_cache,
        set_bitlinear_fp8_mode,
        set_bitlinear_int8_backend,
        set_bitlinear_ternary_backend,
        set_bitlinear_ternary_execution_path,
        set_bitlinear_ternary_wgrad_backend,
    )
    speed_cfg = cfg.get("speed", {})
    # modeを先に設定し、cache allocatorがINT8/FP8両layoutの実コストを使う。
    install_arbor_projection_fusions(base_model)
    fp8_mode = resolve_bitlinear_compute_mode(speed_cfg)
    int8_backend = set_bitlinear_int8_backend(
        str(speed_cfg.get("bitlinear_int8_backend", "auto"))
    )
    ternary_backend = set_bitlinear_ternary_backend(
        str(speed_cfg.get("bitlinear_ternary_backend", "dot_current"))
    )
    ternary_tuning_raw = speed_cfg.get("bitlinear_ternary_tuning", "off")
    if ternary_tuning_raw in (None, False):
        ternary_tuning_raw = "off"
    ternary_execution_default = (
        "legacy_raw"
        if ternary_backend == "dot_current"
        and str(ternary_tuning_raw).lower().replace("-", "_") == "off"
        else "custom_op"
    )
    ternary_execution = set_bitlinear_ternary_execution_path(
        str(
            speed_cfg.get(
                "bitlinear_ternary_execution", ternary_execution_default
            )
        )
    )
    ternary_tuning = configure_bitlinear_ternary_tuning(
        mode=str(ternary_tuning_raw),
        cache_enabled=bool(
            speed_cfg.get("bitlinear_ternary_tuning_cache", True)
        ),
        cache_path=speed_cfg.get(
            "bitlinear_ternary_tuning_cache_path", "auto"
        ),
        fixed_tile=speed_cfg.get("bitlinear_ternary_fixed_tile"),
        warmup=int(speed_cfg.get("bitlinear_ternary_tuning_warmup", 10)),
        iterations=int(speed_cfg.get("bitlinear_ternary_tuning_iters", 30)),
        verbose=bool(
            speed_cfg.get("bitlinear_ternary_tuning_verbose", False)
        ),
    )
    ternary_wgrad_backend = set_bitlinear_ternary_wgrad_backend(
        str(speed_cfg.get("bitlinear_ternary_wgrad_backend", "int8_block"))
    )
    fp8_info = set_bitlinear_fp8_mode(base_model, fp8_mode)
    bitnet_cache_info = configure_bitlinear_training_cache(
        base_model,
        enabled=speed_cfg.get("bitnet_weight_cache", "auto"),
        grad_accum_steps=GradAccumSchedule.from_speed_cfg(speed_cfg).max_accum,
        max_cache_gib=speed_cfg.get("bitnet_weight_cache_gib", 1.25),
        min_numel=int(speed_cfg.get("bitnet_weight_cache_min_numel", 65536)),
    )
    print(
        "[train] bitnet_weight_cache="
        f"{bitnet_cache_info['mode']} enabled={bitnet_cache_info['enabled']} "
        f"cached_layers={bitnet_cache_info['cached_layers']}/"
        f"{bitnet_cache_info['eligible_layers']} "
        f"fused_groups={bitnet_cache_info['fused_groups']} "
        f"cache={bitnet_cache_info['cache_gib']:.2f}GiB "
        f"format={bitnet_cache_info['cache_format']} "
        f"qkv_groups={bitnet_cache_info['qkv_groups']} "
        f"gate_up_groups={bitnet_cache_info['gate_up_groups']}"
    )
    print(
        f"[train] bitlinear_compute_mode={fp8_info['mode']} "
        f"int8_backend={int8_backend} "
        f"ternary_backend={ternary_backend} "
        f"ternary_execution={ternary_execution} "
        f"ternary_tuning={ternary_tuning['mode']} "
        f"ternary_tune_cache={ternary_tuning['cache_path']} "
        f"ternary_plan_entries={ternary_tuning['plan_entries']} "
        f"ternary_wgrad_backend={ternary_wgrad_backend} "
        f"layers={fp8_info['layers']}"
    )
    if (
        _distributed_rank() is not None
        and str(ternary_tuning_raw).lower().replace("-", "_") == "auto"
    ):
        clear_observed_packed_tune_keys()
        _preflight_packed_ternary_tuning(base_model, device, cfg)
        # On rank 0 these are keys actually exercised by the dummy
        # forward/backward; other ranks validate against their cache hit
        # set on the first real step below.
        preflight_tune_keys = observed_packed_tune_keys()
        clear_observed_packed_tune_keys()
        if _distributed_rank() == 0:
            print(
                "[train] packed_ternary_preflight_keys="
                f"{len(preflight_tune_keys)}"
            )
    return refresh_bitlinear_training_cache, preflight_tune_keys


def _preload_resume_packed_tune(
    ckpt: CheckpointManager,
    resume: str,
    device: torch.device,
    speed_cfg: dict,
) -> int | None:
    """Preload checkpoint-persisted packed tuning for a same-GPU resume skip.

    Returns the compatible entry count, ``0`` when present but incompatible,
    and ``None`` when the checkpoint carries no packed-tuning metadata.  This
    only affects the ternary tuner; model initialization and compile warmup
    are intentionally not skipped.
    """
    if device.type != "cuda":
        return None
    if str(speed_cfg.get("bitlinear_ternary_tuning", "off")).lower().replace(
        "-", "_"
    ) != "auto":
        return None
    resolved = ckpt.resolve(resume)
    if resolved is None:
        return None
    meta_path = resolved / "meta.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        print(
            "[bitlinear-tune] resume checkpoint meta is unreadable; "
            "falling back to on-disk cache/benchmark"
        )
        return None
    extra = meta.get("extra")
    payload = extra.get("packed_ternary_tuning") if isinstance(extra, dict) else None
    if payload is None:
        print(
            "[bitlinear-tune] resume checkpoint has no packed ternary tuning "
            "metadata; falling back to on-disk cache/benchmark"
        )
        return None
    try:
        count = preload_packed_tune_checkpoint_payload(payload, device=device)
    except Exception as exc:  # defensive fallback for malformed metadata
        print(
            "[bitlinear-tune] resume checkpoint packed ternary tuning metadata is "
            f"invalid ({type(exc).__name__}: {exc}); "
            "falling back to on-disk cache/benchmark"
        )
        return 0
    if count == 0:
        print(
            "[bitlinear-tune] resume checkpoint packed ternary tuning metadata is "
            "incompatible with current GPU/software; falling back to "
            "on-disk cache/benchmark"
        )
        return 0
    print(
        "[bitlinear-tune] resume skip/reuse compatible packed ternary tuning "
        f"entries={count}; same GPU/software/kernel/shape fingerprint, "
        "skipping benchmark for matched shapes"
    )
    return count


def main(*, observer=None) -> int:
    timing_mark("process_start")
    args = parse_args()
    benchmark_mode = args.benchmark_steps is not None
    timing_mark("parse_args")
    cfg = load_config(args.config)
    cfg = resolve_config_for_run(cfg, args.config, allow_saved_inline=bool(args.resume or args.init_from))
    timing_mark("load_config")
    git_info = git_metadata(_ROOT)
    timing_mark("git_metadata")

    requested_device = str(cfg.get("speed", {}).get("device", "auto"))
    device = pick_device(requested_device)
    initialize_distributed()
    cfg = adapt_config_for_device(cfg, device)
    torch.manual_seed(cfg.get("seed", 42))
    apply_speed_settings(cfg.get("speed", {}))
    timing_mark("seed_and_speed_settings")

    launch = _torchrun_env(require_local_rank=False)
    if launch is None:
        print(f"[train] rank=0 world_size=1 local_rank=0 device={device} torch={torch.__version__}")
    else:
        rank, world_size, local_rank = launch
        print(
            f"[train] rank={rank} world_size={world_size} local_rank={local_rank} "
            f"device={device} torch={torch.__version__}"
        )
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        print(f"[train] cuda_mem_free={free / 2**30:.2f}GiB total={total / 2**30:.2f}GiB")

    # ---- モデル組み立て (Arbor v2: 自己完結 BitNet 階層 Transformer) ----
    # model.arch: arbor (既定) | byte_lm (entropy patching 用の小型バイト LM)
    arch = cfg["model"].get("arch", "arbor")
    if arch == "byte_lm":
        from src.model.arbor import build_byte_lm as build_model
    elif arch == "arbor":
        from src.model.arbor import build_arbor as build_model
    else:
        raise ValueError(f"unknown model.arch: {arch}")
    compute_dtype, use_autocast = resolve_precision(
        cfg.get("speed", {}).get("precision", "bf16")
    )
    param_dtype = resolve_param_dtype(cfg.get("speed", {}).get("param_dtype"), compute_dtype)
    print(f"[train] arch={arch} precision={compute_dtype} param_dtype={param_dtype} autocast={use_autocast}")
    print("[train] building model...")
    timing_mark("before_model_build", device)
    t0 = time.perf_counter()
    build_kwargs = (
        {"load_entropy_weights": not bool(args.resume or args.init_from)}
        if arch == "arbor" else {}
    )
    model = build_model(cfg["model"], **build_kwargs).to(device=device, dtype=param_dtype)
    print(f"[train] model built and moved to {device} in {time.perf_counter() - t0:.1f}s")
    timing_mark("model_build_to_device", device)
    # checkpoint 保存とサンプル生成は compile 前のモデルで行う
    # (compile wrapper を保存すると state dict が _orig_mod. 付きになる)
    base_model = model

    # ---- 重みのみの初期化 (--init-from): 長コンテキスト拡張などの continued pretraining ----
    # RoPE バッファは非永続 (config から再計算) なので max_bytes / rope_theta が
    # 違う checkpoint でも strict ロードできる。step/optimizer/scheduler は新規。
    if args.init_from:
        if args.resume:
            raise SystemExit("[train] ERROR: --init-from と --resume は併用できない")
        from safetensors.torch import load_file as safe_load
        from src.checkpoint_paths import resolve_checkpoint_reference

        init_path = resolve_checkpoint_reference(Path(args.init_from))
        if init_path.is_dir():
            init_path = init_path / "model.safetensors"
        if not init_path.exists():
            raise SystemExit(f"[train] ERROR: --init-from に model.safetensors が無い: {init_path}")
        t0 = time.perf_counter()
        print(f"[train] loading init weights from {init_path}...")
        weights = safe_load(str(init_path), device=str(device))
        if any(k.startswith("_orig_mod.") for k in weights):
            weights = {k.removeprefix("_orig_mod."): v for k, v in weights.items()}
        base_model.load_state_dict(weights, strict=True)
        print(
            f"[train] init_from={init_path} loaded in {time.perf_counter() - t0:.1f}s "
            "(weights only; optimizer/scheduler/step は新規)"
        )

    # ---- チェックポイント管理 ----
    # packed-ternary の resume skip 判定で checkpoint meta を読むため、tuning
    # 設定より先に manager だけを構築する (load はまだ行わない)。
    ckpt_cfg = cfg["checkpoint"]
    ckpt_dir = Path(os.environ.get("CHECKPOINT_DIR", ckpt_cfg["dir"]))
    ckpt = CheckpointManager(
        ckpt_dir,
        keep_last_k=ckpt_cfg.get("keep_last_k", 3),
        keep_every_n_steps=ckpt_cfg.get("keep_every_n_steps"),
        async_save=ckpt_cfg.get("async_save", True),
    )
    if args.resume:
        _preload_resume_packed_tune(ckpt, args.resume, device, cfg.get("speed", {}))

    refresh_bitlinear_training_cache, preflight_tune_keys = configure_training_bitnet(
        base_model, device, cfg
    )

    model = apply_compile_settings(model, cfg["speed"], device)
    validation_compile_cfg = (
        {"enabled": False} if benchmark_mode else cfg.get("validation", {})
    )
    validation_model = build_validation_model(
        base_model, validation_compile_cfg, device
    )
    timing_mark("compile_wrapper_created", device)

    # ---- データ (streaming, メモリに全部載せない) ----
    from src.data.byte_dataset import build_byte_dataloader
    data_cfg = dict(cfg["data"])
    speed_micro_batch = cfg.get("speed", {}).get("micro_batch_size")
    if speed_micro_batch is not None:
        data_micro_batch = data_cfg.get("micro_batch_size")
        if data_micro_batch is not None and int(data_micro_batch) != int(speed_micro_batch):
            print(
                "[train] data.micro_batch_size="
                f"{data_micro_batch} overridden by speed.micro_batch_size={speed_micro_batch}"
            )
        data_cfg["micro_batch_size"] = speed_micro_batch
    else:
        data_cfg.setdefault("micro_batch_size", 4)
    data_cfg.setdefault("seed", cfg.get("seed", 42))
    use_packer = arch == "arbor"
    if use_packer:
        if data_cfg.get("packing", "concat") != "document":
            raise SystemExit("[train] ERROR: Arbor の学習は data.packing: document が必要 (patch 数固定の packing)")
        data_cfg["contiguous"] = True
    # pinned host memory は CUDA の H2D 転送専用の最適化。非 CUDA では効果が無く
    # DataLoader が警告を出すだけなので、結果を変えない範囲で OFF にする。
    if device.type != "cuda" and data_cfg.get("pin_memory", False):
        print(f"[train] pin_memory=OFF (device={device.type}: CUDA 以外は無効)")
        data_cfg["pin_memory"] = False
    eval_hashes = None
    if cfg.get("validation", {}).get("enabled", False) and not benchmark_mode:
        from src.data.eval_split import eval_doc_hashes

        eval_hashes = eval_doc_hashes(cfg["validation"], data_cfg)
        print(f"[train] 評価文書 {len(eval_hashes)} 件を学習から除外 (data/eval_split/)")
    train_loader = build_byte_dataloader(data_cfg, split="train", exclude_doc_hashes=eval_hashes)
    timing_mark("dataloader_object_created", device)

    validation_cfg = cfg.get("validation", {})
    validation_loaders: dict[str, object] = {}
    validation_enabled = (
        bool(validation_cfg.get("enabled", False)) and not benchmark_mode
    )
    if validation_enabled:
        domains = validation_cfg.get("domains", {})
        if not domains:
            raise SystemExit("[train] ERROR: validation.enabled=true だが validation.domains が空")
        val_micro_batch = int(validation_cfg.get("micro_batch_size", data_cfg["micro_batch_size"]))
        for domain_name, domain_cfg in domains.items():
            val_data_cfg = dict(domain_cfg)
            val_data_cfg.setdefault("context_length", data_cfg["context_length"])
            # validation domain は素のテキストコーパス (忘却監視用)。学習側が
            # packing: sft でも、それを継承すると _iter_hf_sft が conversations 列の
            # 無い行から SFT サンプルを作れず有効サンプルを探して無限ストリームする。
            # よって sft は必ず text packing に落とす (domain_cfg で明示指定は尊重)。
            base_packing = data_cfg.get("packing", "concat")
            if base_packing == "sft":
                base_packing = "document"
            val_data_cfg.setdefault("packing", base_packing)
            val_data_cfg.setdefault("byte_offset", data_cfg.get("byte_offset", 4))
            val_data_cfg.setdefault("eos_token_id", data_cfg.get("eos_token_id", 2))
            val_data_cfg.setdefault("pad_token_id", data_cfg.get("pad_token_id", 3))
            val_data_cfg.setdefault("shuffle_buffer", 0)
            val_data_cfg.setdefault("num_workers", 0)
            val_data_cfg.setdefault("pin_memory", data_cfg.get("pin_memory", True))
            val_data_cfg.setdefault("micro_batch_size", val_micro_batch)
            val_data_cfg.setdefault("seed", cfg.get("seed", 42) + 10_000)
            if use_packer:
                val_data_cfg["contiguous"] = True
            validation_loaders[domain_name] = build_byte_dataloader(val_data_cfg, split="validation")
        # 初回 validation で読んだ batch を保持して再利用する (domain 毎 ~17MB)。
        # 2 回目以降はネットワークアクセス無し・毎回同一データで bpb を比較できる。
        validation_batch_cache: dict[str, list[dict[str, torch.Tensor]]] = {}
        print(
            "[train] validation=ON domains={} max_batches={} best_metric=mean_bpb".format(
                ",".join(validation_loaders.keys()),
                int(validation_cfg.get("max_batches", 16)),
            )
        )

    # ---- optimizer / scheduler ----
    optimizer = build_optimizer(model.parameters(), cfg["optim"], model=base_model)
    decay_numel = sum(
        p.numel() for g in optimizer.param_groups if g.get("apply_weight_decay", True)
        for p in g["params"] if p.requires_grad
    )
    no_decay_numel = sum(
        p.numel() for g in optimizer.param_groups if not g.get("apply_weight_decay", True)
        for p in g["params"] if p.requires_grad
    )
    print(
        f"[train] optimizer={cfg['optim'].get('optimizer', 'adamw')} "
        f"groups={len(optimizer.param_groups)} "
        f"decay_params={decay_numel / 1e6:.2f}M no_decay_params={no_decay_numel / 1e6:.2f}M"
    )
    timing_mark("optimizer_created", device)
    # batch size warmup: accum が定常値未満の区間は lr を √(accum/final) 倍する
    accum_schedule = GradAccumSchedule.from_speed_cfg(cfg["speed"])
    total_bytes, total_steps = training_length(cfg["optim"])
    total_raw_targets = cfg["optim"].get("total_raw_byte_targets")
    if total_raw_targets is not None:
        total_raw_targets = int(total_raw_targets)
        if total_raw_targets <= 0 or arch != "byte_lm":
            raise ValueError("total_raw_byte_targets requires a positive ByteLM budget")
    raw_milestones = sorted(int(n) for n in cfg["checkpoint"].get("raw_byte_milestones", []))
    if any(n <= 0 for n in raw_milestones) or (args.stop_after_raw_bytes is not None and args.stop_after_raw_bytes <= 0):
        raise ValueError("raw-byte budgets and milestones must be positive")
    track_raw_bytes = observer is not None or benchmark_mode or bool(raw_milestones) or args.stop_after_raw_bytes is not None or total_raw_targets is not None
    consumed = {"bytes": 0, "raw_byte_targets": 0}
    track_source_raw = track_raw_bytes and not benchmark_mode and arch == "byte_lm"
    source_count = len(data_cfg.get("sources") or [data_cfg.get("source")])
    source_raw_counters = torch.zeros(source_count, 2, dtype=torch.int64, device=device)
    scheduler = build_scheduler(
        optimizer,
        cfg["optim"],
        lr_scale=accum_schedule.lr_scale_at,
        progress=(lambda step: min(1.0, consumed["bytes"] / total_bytes)) if total_bytes else None,
    )
    timing_mark("scheduler_created", device)

    # ---- チェックポイント (manager は tuning skip 判定のため構築済み) ----
    # loss/ema/lr の時系列 (log_every_steps ごとに 1 行追記)。resume 時は追記継続
    # なので、巻き戻した場合は同じ step が重複しうる (プロット時は後勝ちで dedup)。
    if benchmark_mode:
        benchmark_log_dir = Path("logs")
        benchmark_log_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = benchmark_log_dir / (
            f"benchmark_{args.config.stem}_{time.strftime('%Y%m%d-%H%M%S')}_"
            f"{os.getpid()}.jsonl"
        )
        print(f"[train] benchmark_metrics={metrics_path}")
    else:
        metrics_path = ckpt_dir / "metrics.jsonl"

    # ---- 再開処理 ----
    global_step = 0
    best_loss = float("inf")
    if args.resume:
        # model 形状が違う checkpoint を strict=False で黙って部分ロードする事故を防ぐ.
        # checkpoint には保存時の実効 config が入っているので model 節を突き合わせる.
        resolved = ckpt.resolve(args.resume)
        saved_cfg_file = resolved / "config.yaml" if resolved else None
        saved_data_cfg = None
        saved_optim_cfg = None
        if saved_cfg_file is not None and saved_cfg_file.exists():
            saved_cfg = yaml.safe_load(saved_cfg_file.read_text(encoding="utf-8")) or {}
            saved_model_cfg = saved_cfg.get("model", {})
            saved_data_cfg = saved_cfg.get("data")
            saved_optim_cfg = saved_cfg.get("optim")
            if saved_model_cfg and saved_model_cfg != cfg["model"]:
                diff_keys = sorted(
                    k for k in set(saved_model_cfg) | set(cfg["model"])
                    if saved_model_cfg.get(k) != cfg["model"].get(k)
                )
                compatible_diff_keys: set[str] = set()
                blocking_diff_keys = [k for k in diff_keys if k not in compatible_diff_keys]
                msg = (
                    f"checkpoint の model 設定と現在の config が不一致: {diff_keys}. "
                    f"再開するなら `--config {saved_cfg_file}` を使うか、"
                    "意図的なら --allow-config-mismatch を付ける。"
                )
                if blocking_diff_keys and not args.allow_config_mismatch:
                    raise SystemExit(f"[train] ERROR: {msg}")
                if blocking_diff_keys:
                    print(f"[train] WARNING: {msg}")
                else:
                    print(
                        "[train] compatible model config diff allowed on resume: "
                        f"{diff_keys}"
                    )
        timing_mark("before_checkpoint_load", device)
        t0 = time.perf_counter()
        print(f"[train] loading checkpoint resume={args.resume}...")
        meta, dl_state = ckpt.load(args.resume, base_model, optimizer, scheduler, map_location=device)
        print(f"[train] checkpoint loaded in {time.perf_counter() - t0:.1f}s")
        timing_mark("checkpoint_loaded", device)
        global_step = meta.global_step
        best_loss = meta.best_loss
        if "consumed_bytes" in meta.extra:
            consumed["bytes"] = int(meta.extra["consumed_bytes"])
        elif total_bytes:
            raise SystemExit("[train] ERROR: checkpoint に consumed_bytes が無く optim.total_bytes の進行を復元できない")
        optim_diff_keys = (
            sorted(
                k for k in set(saved_optim_cfg or {}) | set(cfg["optim"])
                if (saved_optim_cfg or {}).get(k) != cfg["optim"].get(k)
            )
            if saved_optim_cfg
            else []
        )
        config_base_lr = float(cfg["optim"]["lr"])
        loaded_base_lrs = [float(v) for v in getattr(scheduler, "base_lrs", [])]
        loaded_current_lrs = [float(v) for v in scheduler.get_last_lr()]
        lr_base_mismatch = any(
            abs(v - config_base_lr) > max(1e-12, abs(config_base_lr) * 1e-9)
            for v in loaded_base_lrs
        )
        if args.rebase_lr_on_resume:
            lrs = rebase_scheduler_lr(optimizer, scheduler, config_base_lr)
            print(
                "[train] rebase_lr_on_resume=ON "
                f"optim_diff={optim_diff_keys} "
                f"old_base_lrs={[f'{v:.3e}' for v in loaded_base_lrs]} "
                f"old_current_lr={loaded_current_lrs[0]:.3e} "
                f"base_lr={config_base_lr:.3e} current_lr={lrs[0]:.3e}"
            )
        elif optim_diff_keys or lr_base_mismatch:
            print(
                "[train] WARNING: checkpoint の optimizer/scheduler state は復元済み。"
                f" optim_diff={optim_diff_keys} "
                f"checkpoint_base_lrs={[f'{v:.3e}' for v in loaded_base_lrs]} "
                f"config_lr={config_base_lr:.3e} current_lr={loaded_current_lrs[0]:.3e}. "
                "LR だけ変えて続行するなら --rebase-lr-on-resume を付ける。"
            )
        if refresh_bitlinear_training_cache is not None:
            refreshed = refresh_bitlinear_training_cache(base_model)
            if refreshed:
                print(f"[train] bitnet_weight_cache refreshed after resume layers={refreshed}")
        if track_raw_bytes and not benchmark_mode:
            saved_raw_count = meta.extra.get("consumed_raw_byte_targets")
            if saved_raw_count is None:
                raise ValueError("raw-byte research resume requires a checkpoint with cumulative raw target counts")
            consumed["raw_byte_targets"] = int(saved_raw_count)
            if track_source_raw:
                saved_source_counts = meta.extra.get("source_raw_counters")
                if saved_source_counts is None:
                    raise ValueError("raw-byte source accounting is missing from resume checkpoint")
                restored_counts = torch.tensor(saved_source_counts, dtype=torch.int64, device=device)
                if restored_counts.shape != source_raw_counters.shape:
                    raise ValueError("raw-byte source accounting shape differs on resume")
                source_raw_counters.copy_(restored_counts)
        pending_prefetch_batch = None
        pending_cpu_batches = None
        pending_packer_state = None
        pending_packed_batches = None
        if dl_state is not None:
            if isinstance(dl_state, dict):
                pending_prefetch_batch = dl_state.pop("_cuda_prefetch_next_batch", None)
                pending_cpu_batches = dl_state.pop("_cpu_prefetch_pending", None)
                pending_packer_state = dl_state.pop("_patch_packer", None)
                pending_packed_batches = dl_state.pop("_packed_pending", None)
                if pending_prefetch_batch is not None or pending_cpu_batches or pending_packed_batches:
                    print(
                        "[train] resume in-flight batches: cuda_staged={} cpu_pending={} packed_pending={}".format(
                            int(pending_prefetch_batch is not None),
                            len(pending_cpu_batches or []),
                            len(pending_packed_batches or []),
                        )
                    )
            if not should_restore_dataloader_state(saved_data_cfg, data_cfg):
                print(
                    "[train] WARNING: checkpoint の data 設定が現在の config と不一致のため "
                    "dataloader state は復元しない。model/optimizer/scheduler は resume し、"
                    "新しいデータ混合は先頭から開始する。"
                )
                pending_prefetch_batch = None
                pending_cpu_batches = None
                pending_packer_state = None
                pending_packed_batches = None
            else:
                train_loader.load_state_dict(dl_state)
        print(f"[train] resumed from step={global_step}, best_loss={best_loss:.4f}")
        if validation_enabled and meta.extra.get("best_metric") != "validation_raw_byte_bpb_v1":
            best_loss = float("inf")
            print("[train] reset best metric: legacy objective BPB is not comparable to raw-byte BPB")
    else:
        pending_prefetch_batch = None
        pending_cpu_batches = None
        pending_packer_state = None
        pending_packed_batches = None

    packer = None
    if use_packer:
        from src.data.patch_packer import PatchPacker, PrefetchedPacker

        def make_packer(compile_entropy: bool = False) -> PatchPacker:
            return PatchPacker(
                base_model.cfg, base_model.entropy_model, chunk_len=int(data_cfg["context_length"]), device=device,
                compute_dtype=compute_dtype, use_autocast=use_autocast, compile_entropy=compile_entropy,
                byte_buckets=cfg["speed"].get("byte_buckets"),
            )

        packer = make_packer(compile_entropy=bool(cfg["speed"].get("torch_compile", False)) and device.type == "cuda")
        if pending_packer_state is not None:
            packer.load_state_dict(pending_packer_state)
            print(f"[train] resume patch packer: lanes={len(packer.lanes)}")
        print(
            f"[train] patch_packer=ON seq_patches={base_model.cfg.seq_patches} "
            f"max_bytes={base_model.cfg.max_bytes} chunk={data_cfg['context_length']} "
            f"bytelm_stream={packer.entropy_fn is not None}"
        )

    # ---- 学習ループ ----
    stop = StopFlag()
    meter = ThroughputMeter(window=cfg["logging"].get("throughput_window", 50))
    effective_cfg = copy.deepcopy(cfg)
    if (
        "entropy_lm_config" in effective_cfg
        and effective_cfg.get("model", {}).get("entropy_model") is not None
    ):
        # Saved checkpoint configs must be self-contained without violating
        # the single-source entropy_lm_config vs inline model.entropy_model rule.
        effective_cfg["entropy_lm_config_resolved"] = effective_cfg.pop("entropy_lm_config")
    effective_cfg["data"] = dict(data_cfg)
    effective_cfg["checkpoint"] = dict(ckpt_cfg)
    effective_cfg["checkpoint"]["dir"] = str(ckpt_dir)
    cfg_hash = config_hash(effective_cfg)
    run_info = run_metadata(args, device)
    run_info["entropy_patching"] = entropy_patching_metadata(base_model, compute_dtype)
    if observer is not None:
        observer.initial(base_model, effective_cfg, run_info["entropy_patching"])
    run_info["data_resume_mode"] = data_cfg.get("resume_mode", "best_effort")
    print(f"[train] data_resume_mode={run_info['data_resume_mode']} "
          "(exact requires pinned data, num_workers=0, and stateful shuffle)")
    save_every = ckpt_cfg["save_every_steps"]
    grad_accum = accum_schedule.final_accum
    if not accum_schedule.is_constant:
        print(f"[train] grad_accum_steps={accum_schedule.describe()}")
    sync_each_step = bool(cfg["speed"].get("sync_each_step", False))
    cuda_prefetch = bool(cfg["speed"].get("cuda_prefetch", False)) and device.type == "cuda"
    entropy_prefetch_mode = str(cfg["speed"].get("entropy_prefetch_mode", "overlap"))
    if entropy_prefetch_mode not in ("overlap", "synchronous"):
        raise ValueError("entropy_prefetch_mode must be overlap or synchronous")
    if packer is not None:
        print(f"[train] entropy_prefetch_mode={entropy_prefetch_mode}")
        if entropy_prefetch_mode == "synchronous":
            # The CUDA preloader also calls next(source). Disable it so the
            # packer cannot enqueue the next ByteLM pass beside this step.
            cuda_prefetch = False
    # CPU 側 packing の先読み深さ。num_workers>0 なら DataLoader が既に並列なので無効。
    cpu_prefetch_depth = int(cfg["speed"].get("cpu_prefetch_depth", 3))
    if int(data_cfg.get("num_workers", 0)) != 0:
        cpu_prefetch_depth = 0
    log_every = cfg["logging"].get("log_every_steps", 20)
    byte_kind_metrics = bool(cfg["logging"].get("byte_kind_metrics", False))
    if benchmark_mode:
        total_steps = global_step + int(args.benchmark_steps)
        print(
            "[train] benchmark_mode=ON "
            f"steps={args.benchmark_steps} checkpoint=OFF validation=OFF sampling=OFF"
        )
    micro_batch = data_cfg.get("micro_batch_size")
    context_length = data_cfg.get("context_length")
    if packer is not None:
        print(
            "[train] throughput_meter="
            f"optimizer_step rolling_window={meter.window} log_every={log_every} "
            f"micro_batch={micro_batch} grad_accum={grad_accum} "
            f"seq_patches={packer.seq_patches} patches_per_update={int(micro_batch) * packer.seq_patches * int(grad_accum)} "
            f"max_bytes={packer.max_bytes} (bytes/update は区切り次第)"
        )
    elif micro_batch and context_length:
        bytes_per_update = int(micro_batch) * int(context_length) * int(grad_accum)
        print(
            "[train] throughput_meter="
            f"optimizer_step rolling_window={meter.window} log_every={log_every} "
            f"micro_batch={micro_batch} grad_accum={grad_accum} "
            f"context_length={context_length} bytes_per_update={bytes_per_update}"
        )
        if int(micro_batch) < 4:
            print(
                "[train] speed_profile=low_vram "
                "micro_batch<4 lowers GPU occupancy; README steady-state notes assume a larger micro-batch"
            )
    else:
        print(
            "[train] throughput_meter="
            f"optimizer_step rolling_window={meter.window} log_every={log_every} "
            f"grad_accum={grad_accum}"
        )
    steady_after_steps = int(cfg["logging"].get("steady_after_steps", meter.window))
    print(
        "[train] note=early bytes/s includes compile/warmup; "
        "use phase=steady logs for throughput decisions"
    )

    # checkpoint 保存時のサンプル生成 (任意)。学習を止めないよう失敗は警告に留める.
    sampling_cfg = cfg.get("sampling", {})
    sampling_enabled = bool(sampling_cfg.get("enabled", False)) and not benchmark_mode
    if sampling_enabled:
        print(
            "[train] sampling=ON prompts={} max_new_bytes={}".format(
                len(sampling_cfg.get("prompts", [])),
                sampling_cfg.get("max_new_bytes", 100),
            )
        )
        if bool(sampling_cfg.get("use_cache", False)):
            print("[train] sampling.use_cache=ON")

    # checkpoint 保存時の固定 good/bad target probe (任意)。
    probes_cfg = cfg.get("probes", {})
    probes_enabled = bool(probes_cfg.get("enabled", False)) and not benchmark_mode
    if probes_enabled:
        probe_items = probes_cfg.get("items", [])
        if not probe_items:
            raise SystemExit("[train] ERROR: probes.enabled=true だが probes.items が空")
        print(f"[train] probes=ON items={len(probe_items)}")

    def sample_at_checkpoint(step_dir: Path, step: int) -> None:
        from src.infer.generate import generate_samples

        prompts = sampling_cfg.get("prompts") or ["The ", "日本の"]
        base_model.eval()
        try:
            t0 = time.perf_counter()
            samples = generate_samples(
                base_model,
                prompts,
                max_new_bytes=int(sampling_cfg.get("max_new_bytes", 100)),
                temperature=float(sampling_cfg.get("temperature", 0.8)),
                top_p=float(sampling_cfg.get("top_p", 0.95)),
                max_context=int(cfg["model"].get("max_bytes") or context_length or 2048),
                seed=int(sampling_cfg.get("seed", 42)),
                use_cache=bool(sampling_cfg.get("use_cache", False)),
            )
            lines = [f"# step {step}"]
            for prompt, text in samples:
                print(f"[sample] step={step} prompt={prompt!r} -> {text!r}")
                lines.append(f"\n## prompt: {prompt}\n{text}")
            # checkpoint がまだ background thread で書き込み中なら、ここで待つ
            # (step_dir はそれまで存在しない)。待ち時間は generate_samples の
            # GPU 処理と write の重なりぶん相殺されるので、通常はほぼ即座に返る。
            ckpt.wait_for_pending_save()
            (step_dir / "samples.txt").write_text("\n".join(lines), encoding="utf-8")
            print(f"[sample] wrote {step_dir / 'samples.txt'} in {time.perf_counter() - t0:.1f}s")
        except Exception as e:  # noqa: BLE001 - サンプル生成失敗で学習は止めない
            print(f"[sample] generation failed (continuing training): {type(e).__name__}: {e}")
        finally:
            base_model.train()

    def probes_at_checkpoint(step_dir: Path, step: int) -> dict[str, dict[str, float]] | None:
        from src.eval.probes import run_text_probes

        try:
            t0 = time.perf_counter()
            results = run_text_probes(
                base_model,
                probes_cfg.get("items", []),
                device=device,
                dtype=compute_dtype,
            )
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "step": step,
                    "probe": results,
                    "time": time.time(),
                }, ensure_ascii=False) + "\n")
            ckpt.wait_for_pending_save()
            (step_dir / "probes.json").write_text(
                json.dumps({"step": step, "probe": results}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            parts = " ".join(
                f"{name}:good={vals['good_bpb']:.4f} "
                f"bad_min={vals['bad_min_bpb']:.4f} margin={vals['margin']:.4f}"
                for name, vals in results.items()
            )
            print(f"[probe] step={step} {parts} elapsed={time.perf_counter() - t0:.1f}s")
            return results
        except Exception as e:  # noqa: BLE001 - probe 失敗で学習は止めない
            print(f"[probe] failed (continuing training): {type(e).__name__}: {e}")
            return None

    def make_checkpoint_meta(
        *,
        step: int,
        best_value: float,
        validation_results: dict[str, float] | None,
        validation_status: str,
    ) -> CheckpointMeta:
        packed_tune_payload = None
        if device.type == "cuda":
            try:
                packed_tune_payload = make_packed_tune_checkpoint_payload(
                    device=device
                )
            except Exception as exc:  # checkpoint saving must not fail on this
                print(
                    "[bitlinear-tune] could not snapshot packed tuning for "
                    f"checkpoint: {type(exc).__name__}: {exc}"
                )
        extra = {
            "git": git_info,
            "run": run_info,
            "best_metric": (
                "validation_raw_byte_bpb_v1" if validation_enabled else "train_ema_loss"
            ),
            "validation": validation_results,
            "validation_status": validation_status,
            "consumed_bytes": consumed["bytes"],
            "consumed_raw_byte_targets": consumed["raw_byte_targets"] if track_raw_bytes else None,
            "training_budget_version": "raw_targets_v1" if total_raw_targets is not None else "legacy_v1",
            "total_raw_byte_targets": total_raw_targets,
            "scheduler_clock": "consumed_input_bytes" if total_bytes else "optimizer_steps",
            "scheduler_total_steps": total_steps,
            "raw_byte_milestones_at_step": milestones_this_step,
            "source_raw_counters": source_raw_counters.cpu().tolist() if track_source_raw else None,
            "source_raw_counter_columns": ["consumed_input_raw_bytes", "valid_raw_byte_targets"],
        }
        if packed_tune_payload is not None:
            extra["packed_ternary_tuning"] = packed_tune_payload
        return CheckpointMeta(
            global_step=step,
            best_loss=best_value,
            config_hash=cfg_hash,
            git_sha=(
                git_info.get("sha")
                if isinstance(git_info.get("sha"), str)
                else None
            ),
            git_dirty=(
                git_info.get("dirty")
                if isinstance(git_info.get("dirty"), bool)
                else None
            ),
            wandb_run_id=os.environ.get("WANDB_RUN_ID"),
            extra=extra,
        )

    model.train()
    preserve_grad_buffers = (
        device.type == "cuda"
        and uses_cudagraph_compile(cfg["speed"])
        and accum_schedule.max_accum > 1
    )
    fused_grad_accum = False
    if preserve_grad_buffers:
        # BitLinear の dW を cuBLASLt beta=1 で param.grad へ直接累積する (AccumulateGrad
        # の bf16 add = param bytes×3×micro-step の DRAM 往復を省く)。ternary + FP8 dW
        # 経路専用。既定 ON、speed.bitlinear_fused_grad_accum: false で従来経路。
        fused_grad_accum = bool(cfg["speed"].get("bitlinear_fused_grad_accum", True)) and (
            resolve_bitlinear_compute_mode(cfg["speed"]) == "ternary"
        )
        grad_buffer_count, grad_buffer_bytes, fused_count = prepare_cudagraph_gradient_buffers(
            model, optimizer, fused_grad_accum=fused_grad_accum
        )
        print(
            "[train] cudagraph_grad_buffers="
            f"persistent tensors={grad_buffer_count} "
            f"memory={grad_buffer_bytes / 2**30:.2f}GiB "
            f"fused_grad_accum={'ON' if fused_grad_accum else 'OFF'} modules={fused_count}"
        )
    else:
        optimizer.zero_grad(set_to_none=True)
    accum_loss_tensor: torch.Tensor | None = None
    best_loss_tensor = torch.tensor(best_loss, device=device, dtype=torch.float32)
    # validation が無効な場合は EMA train loss を best に使う。validation が
    # 有効なら checkpoint 保存時の mean bpb だけで best を更新する。
    ema_loss_tensor: torch.Tensor | None = None
    ema_decay = float(cfg["logging"].get("best_ema_decay", 0.98))
    # 「前回保存以降に best (EMA 最小) が更新されたか」。保存 step 単発の判定だと
    # 保存間に更新があっても symlink が動かない (best が古い step を指し続ける)
    best_improved_tensor = torch.tensor(False, device=device)
    interval_t0 = time.perf_counter()
    interval_bytes = 0
    interval_raw_targets: torch.Tensor | None = None
    interval_patches = 0
    interval_rows = 0
    interval_short_rows = 0
    interval_frame_bytes = 0
    interval_fill_ratio_tensor: torch.Tensor | None = None
    interval_fill_samples = 0
    interval_byte_kind: dict[str, torch.Tensor] = {}
    interval_cpu_ms = {
        "batch_wait": 0.0,
        "h2d": 0.0,
        "step": 0.0,
    }
    cuda_records: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {
        "forward": [],
        "backward": [],
        "optimizer": [],
    }
    cpu_records_ms = {
        "forward": 0.0,
        "backward": 0.0,
        "optimizer": 0.0,
    }
    stop_notice_printed = False
    interval_steps = 0
    logs_emitted = 0

    def start_gpu_section(name: str):
        if device.type != "cuda":
            return time.perf_counter()
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        return start

    def end_gpu_section(name: str, start) -> None:
        if device.type != "cuda":
            cpu_records_ms[name] += (time.perf_counter() - start) * 1000.0
            return
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        cuda_records[name].append((start, end))

    def collect_section_ms() -> dict[str, float]:
        if device.type != "cuda":
            values = dict(cpu_records_ms)
            for key in cpu_records_ms:
                cpu_records_ms[key] = 0.0
            return values
        values = {
            name: sum(start.elapsed_time(end) for start, end in records)
            for name, records in cuda_records.items()
        }
        for records in cuda_records.values():
            records.clear()
        return values

    cpu_prefetcher: ThreadedBatchPrefetcher | None = None
    packer_prefetcher = None

    def make_data_iter():
        nonlocal pending_prefetch_batch, pending_cpu_batches, cpu_prefetcher
        nonlocal packer_prefetcher, pending_packed_batches
        timing_mark("make_data_iter_start", device)
        if packer_prefetcher is not None:
            packer_prefetcher.close()
            packer_prefetcher = None
        if cpu_prefetcher is not None:
            cpu_prefetcher.close()
            cpu_prefetcher = None
        if cpu_prefetch_depth > 0:
            cpu_prefetcher = ThreadedBatchPrefetcher(
                train_loader, depth=cpu_prefetch_depth, initial_batches=pending_cpu_batches
            )
            source_iter = cpu_prefetcher
        elif pending_cpu_batches:
            # checkpoint に未消費 batch が残っている状態で cpu_prefetch を無効化して
            # resume した場合もデータを落とさない
            source_iter = itertools.chain(iter(pending_cpu_batches), iter(train_loader))
        else:
            source_iter = iter(train_loader)
        pending_cpu_batches = None
        timing_mark("train_loader_iter_created", device)
        if packer is not None:
            packer.set_source(source_iter)
            packer_prefetcher = PrefetchedPacker(
                packer, int(data_cfg["micro_batch_size"]), depth=max(cpu_prefetch_depth, 1),
                initial_batches=pending_packed_batches, device=device,
                mode=entropy_prefetch_mode,
            )
            pending_packed_batches = None
            source_iter = packer_prefetcher
        if not cuda_prefetch:
            if pending_prefetch_batch is not None:
                # Changing stream policy must replay an already prepared
                # CUDA batch before consuming the restored packer/source.
                source_iter = itertools.chain([pending_prefetch_batch], source_iter)
                pending_prefetch_batch = None
            return source_iter
        initial_batch = pending_prefetch_batch
        pending_prefetch_batch = None
        data_iter = CudaBatchPrefetcher(
            source_iter, device, initial_batch=initial_batch, cpu_keys=("n_bytes", "n_patches"),
        )
        timing_mark("make_data_iter_done", device)
        return data_iter

    loss_unit = int(data_cfg["micro_batch_size"]) * (
        packer.max_bytes if packer is not None else int(data_cfg["context_length"])
    )
    if cuda_prefetch:
        print("[train] cuda_prefetch=ON")
    if cpu_prefetch_depth > 0:
        print(f"[train] cpu_prefetch=ON depth={cpu_prefetch_depth}")

    # ---- 単発 torch.profiler (ARBOR_TORCH_PROFILE="wait,active") ----
    # 例: ARBOR_TORCH_PROFILE=25,2 → 25 optimizer step 待って 2 step 分の
    # CPU+CUDA トレースを logs/ に chrome trace として書き出し、以後は通常続行。
    # optimizer 境界の GPU アイドル (dmon で sm が 1 step 毎に落ちる) の調査用。
    prof_spec = os.environ.get("ARBOR_TORCH_PROFILE")
    prof_wait: int | None = None
    prof_active = 0
    if prof_spec:
        try:
            prof_wait, prof_active = (int(x) for x in prof_spec.split(","))
            print(f"[train] torch profiler armed: wait={prof_wait} active={prof_active}")
        except ValueError:
            print(f"[train] WARNING: ARBOR_TORCH_PROFILE='{prof_spec}' は 'wait,active' 形式でないため無視")
            prof_wait = None
    torch_prof = None
    prof_steps_done = 0

    # Nsight Systems capture range (ARBOR_NSYS_PROFILE="wait,active").
    # nsys側は --capture-range=cudaProfilerApi を指定し、compile後のstepだけ採取する。
    nsys_spec = os.environ.get("ARBOR_NSYS_PROFILE")
    nsys_wait: int | None = None
    nsys_active_steps = 0
    nsys_capturing = False
    if nsys_spec:
        try:
            nsys_wait, nsys_active_steps = (int(x) for x in nsys_spec.split(","))
            if nsys_wait < 0 or nsys_active_steps <= 0:
                raise ValueError
            if device.type != "cuda":
                raise RuntimeError("CUDA device is required")
            print(
                f"[train] Nsight capture armed: wait={nsys_wait} "
                f"active={nsys_active_steps}"
            )
        except (RuntimeError, ValueError):
            print(
                f"[train] WARNING: ARBOR_NSYS_PROFILE='{nsys_spec}' requires "
                "CUDA and 'wait,active' with wait>=0, active>0; ignoring"
            )
            nsys_wait = None

    def nsys_range(name: str):
        if nsys_capturing:
            return torch.cuda.nvtx.range(name)
        return nullcontext()

    if sync_each_step:
        print("[train] sync_each_step=ON")

    first_step_in_process = True
    first_step_t0 = time.perf_counter()
    data_iter = make_data_iter()
    def training_done() -> bool:
        return training_budget_done(global_step, consumed["bytes"], consumed["raw_byte_targets"],
            total_steps=total_steps, total_bytes=total_bytes, total_raw_targets=total_raw_targets,
            stage_raw_targets=args.stop_after_raw_bytes)

    def next_training_batch():
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            if not data_cfg.get("repeat_on_exhaustion", True):
                raise RuntimeError(
                    "Research corpus exhausted before its raw-byte budget; refusing to repeat data"
                )
            data_iter = make_data_iter()
            try:
                return next(data_iter)
            except StopIteration as exc:
                raise RuntimeError("training dataloader yielded no batches") from exc

    while not training_done():
        nvtx_pushed = False
        try:
            if (
                nsys_wait is not None
                and not nsys_capturing
                and prof_steps_done == nsys_wait
            ):
                try:
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStart()
                    nsys_capturing = True
                    print(
                        f"[train] Nsight capture started @ step={global_step}",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001 - optional diagnostics
                    print(
                        f"[train] WARNING: Nsight capture start failed: {exc}",
                        flush=True,
                    )
                    nsys_wait = None
            if prof_wait is not None and torch_prof is None and prof_steps_done == prof_wait:
                try:
                    torch.cuda.synchronize()
                    torch_prof = torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ],
                    )
                    torch_prof.__enter__()
                    print(f"[train] torch profiler started @ step={global_step}", flush=True)
                except Exception as exc:  # noqa: BLE001 - 調査用機能で学習は止めない
                    print(f"[train] WARNING: torch profiler start failed: {exc}", flush=True)
                    torch_prof = None
                    prof_wait = None
            if nsys_capturing:
                torch.cuda.nvtx.range_push("arbor.step")
                nvtx_pushed = True
            step_t0 = time.perf_counter()
            if observer is not None:
                observer.begin_step()
            bytes_this_step = 0
            raw_targets_this_step = None
            raw_milestone_crossed = False
            milestones_this_step = []
            grad_accum = accum_schedule.accum_at(global_step)
            # step 内で共通の固定分母 (枠の長さが micro-batch ごとに違っても同じ) で backward し、
            # optimizer の前に有効 label 数で補正する (全 byte を等重みに)
            loss_denom = 0
            valid_labels = None
            for micro in range(grad_accum):
                if global_step == 0:
                    timing_mark(f"step0_micro{micro}_before_next_batch", device)
                if first_step_in_process and micro == 0:
                    print("[train] 最初の batch 待ち (データ準備)...", flush=True)
                t0 = time.perf_counter()
                batch = next_training_batch()
                interval_cpu_ms["batch_wait"] += (time.perf_counter() - t0) * 1000.0
                if first_step_in_process and micro == 0:
                    print(f"[train] 最初の batch ready ({time.perf_counter() - t0:.1f}s)。"
                          "初回 step 実行中 (torch.compile / CUDA graph 捕獲)...", flush=True)
                    first_step_t0 = time.perf_counter()
                if global_step == 0:
                    timing_mark(f"step0_micro{micro}_batch_ready", device)
                t0 = time.perf_counter()
                if cuda_prefetch:
                    inputs = batch["input_ids"]
                    labels = batch["labels"]
                else:
                    inputs = batch["input_ids"].to(device, non_blocking=True)
                    labels = batch["labels"].to(device, non_blocking=True)
                model_args = (inputs,)
                if "patch_starts" in batch:
                    model_args += (batch["patch_starts"].to(device, non_blocking=True),)
                interval_cpu_ms["h2d"] += (time.perf_counter() - t0) * 1000.0
                if global_step == 0:
                    timing_mark(f"step0_micro{micro}_batch_on_device", device)
                if "n_bytes" in batch:
                    batch_bytes = int(batch["n_bytes"].sum())
                    interval_frame_bytes += inputs.numel()
                    interval_patches += int(batch["n_patches"].sum())
                    interval_rows += int(batch["n_patches"].numel())
                    interval_short_rows += int((batch["n_patches"] < packer.seq_patches).sum())
                else:
                    batch_bytes = inputs.numel()
                bytes_this_step += batch_bytes
                interval_bytes += batch_bytes
                if "fill_ratio" in batch:
                    fill_ratio = batch["fill_ratio"].detach().float()
                    interval_fill_ratio_tensor = (
                        fill_ratio.sum()
                        if interval_fill_ratio_tensor is None
                        else interval_fill_ratio_tensor + fill_ratio.sum()
                    )
                    interval_fill_samples += int(fill_ratio.numel())
                amp_context = (
                    torch.autocast(device_type=device.type, dtype=compute_dtype)
                    if use_autocast
                    else nullcontext()
                )
                with amp_context:
                    if global_step == 0:
                        timing_mark(f"step0_micro{micro}_before_forward", device)
                    fwd_start = start_gpu_section("forward")
                    with nsys_range("arbor.forward"):
                        if device.type == "cuda" and uses_cudagraph_compile(cfg["speed"]):
                            # CUDAGraph Trees cannot always infer the micro-step
                            # boundary used by gradient accumulation. Mark every
                            # model invocation explicitly so a replay does not
                            # overwrite tensors still owned by the previous tree.
                            torch.compiler.cudagraph_mark_step_begin()
                        out = model(*model_args)
                    end_gpu_section("forward", fwd_start)
                    if global_step == 0:
                        timing_mark(f"step0_micro{micro}_forward_done", device)
                    if byte_kind_metrics:
                        flat_losses = torch.nn.functional.cross_entropy(
                            out.logits.flatten(0, 1),
                            labels.flatten(),
                            ignore_index=-100,
                            reduction="none",
                        )
                        # flat_losses[valid].mean() は boolean インデックスで
                        # device→host 同期するため、マスク乗算 + sum で同値を取る
                        valid_f = (labels.flatten() != -100).to(flat_losses.dtype)
                        loss = (flat_losses * valid_f).sum() / (grad_accum * loss_unit)
                        stats = byte_kind_loss_stats(flat_losses, labels, cpu=False)
                        for key, value in stats.items():
                            if not torch.is_tensor(value):
                                value = torch.tensor(value, device=device)
                            interval_byte_kind[key] = interval_byte_kind.get(key, value.new_zeros(())) + value
                    else:
                        loss = torch.nn.functional.cross_entropy(
                            out.logits.flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="sum",
                        ) / (grad_accum * loss_unit)
                loss_denom = grad_accum * loss_unit
                n_valid = (labels != -100).sum()
                valid_labels = n_valid if valid_labels is None else valid_labels + n_valid
                if track_raw_bytes:
                    raw_mask = (labels >= 4) & (labels < 260)
                    raw_targets = raw_mask.sum()
                    if track_source_raw:
                        source_index = batch.get("source_id")
                        if source_index is None:
                            source_index = torch.zeros(inputs.size(0), device=device, dtype=torch.long)
                        else:
                            source_index = source_index.to(device=device, dtype=torch.long)
                        source_raw_counters[:, 0].scatter_add_(0, source_index, ((inputs >= 4) & (inputs < 260)).sum(1))
                        source_raw_counters[:, 1].scatter_add_(0, source_index, raw_mask.sum(1))
                    raw_targets_this_step = raw_targets if raw_targets_this_step is None else raw_targets_this_step + raw_targets
                    interval_raw_targets = (
                        raw_targets if interval_raw_targets is None else interval_raw_targets + raw_targets
                    )
                if global_step == 0:
                    timing_mark(f"step0_micro{micro}_before_backward", device)
                bwd_start = start_gpu_section("backward")
                with nsys_range("arbor.backward"):
                    loss.backward()
                end_gpu_section("backward", bwd_start)
                if observer is not None:
                    observer.consumed(inputs, labels, model_args[1])
                if global_step == 0:
                    timing_mark(f"step0_micro{micro}_backward_done", device)
                detached_loss = loss.detach()
                accum_loss_tensor = (
                    detached_loss
                    if accum_loss_tensor is None
                    else accum_loss_tensor + detached_loss
                )
                if stop.requested and not stop_notice_printed:
                    remaining = grad_accum - micro - 1
                    print(
                        "[train] stop requested during accumulation: "
                        f"step={global_step + 1} micro={micro + 1}/{grad_accum}; "
                        f"finishing {remaining} remaining microbatches before optimizer/save. "
                        "Press again to force-exit.",
                        flush=True,
                    )
                    stop_notice_printed = True

            grad_scale = loss_denom / valid_labels.clamp_min(1).float()
            accum_loss_tensor = accum_loss_tensor * grad_scale
            preclip_norm = scale_and_clip_grads_(model.parameters(), grad_scale, cfg["optim"].get("grad_clip"))
            if observer is not None:
                observer.before_update(accum_loss_tensor, preclip_norm, optimizer.param_groups[0]["lr"])
            consumed["bytes"] += bytes_this_step
            if raw_targets_this_step is not None:
                before_raw = consumed["raw_byte_targets"]
                consumed["raw_byte_targets"] += int(raw_targets_this_step.cpu())
                milestones_this_step = [n for n in raw_milestones if before_raw < n <= consumed["raw_byte_targets"]]
                raw_milestone_crossed = bool(milestones_this_step)
            if fused_grad_accum:
                verify_fused_grad_accum_buffers(base_model)
            opt_start = start_gpu_section("optimizer")
            with nsys_range("arbor.optimizer"):
                optimizer.step()
                if refresh_bitlinear_training_cache is not None:
                    refresh_bitlinear_training_cache(base_model)
                scheduler.step()
                optimizer.zero_grad(set_to_none=not preserve_grad_buffers)
            end_gpu_section("optimizer", opt_start)
            if global_step == 0 and preflight_tune_keys is not None:
                real_step_keys = observed_packed_tune_keys()
                if _distributed_rank() == 0:
                    if real_step_keys != preflight_tune_keys:
                        raise RuntimeError(
                            "packed ternary preflight TuneKey coverage mismatch: "
                            "preflight="
                            f"{sorted((key.to_dict() for key in preflight_tune_keys), key=lambda item: json.dumps(item, sort_keys=True))} "
                            "first_step="
                            f"{sorted((key.to_dict() for key in real_step_keys), key=lambda item: json.dumps(item, sort_keys=True))}"
                        )
                else:
                    # Any missing rank-0 cache key already fails inside the
                    # tuner.  Logging the observed set gives an actionable
                    # confirmation that the rank did not tune lazily.
                    print(
                        "[train] packed_ternary_first_step_cache_keys="
                        f"{len(real_step_keys)} rank={_distributed_rank()}"
                    )
            if nvtx_pushed:
                torch.cuda.nvtx.range_pop()
                nvtx_pushed = False

            global_step += 1
            if observer is not None:
                observer.updated(global_step, consumed, bytes_this_step, step_t0)
            interval_steps += 1
            if first_step_in_process:
                first_step_in_process = False
                print(f"[train] 初回 step 完了 ({time.perf_counter() - first_step_t0:.1f}s)。"
                      f"次のログは step={(global_step // log_every + 1) * log_every}",
                      flush=True)
            if device.type == "cuda" and sync_each_step:
                torch.cuda.synchronize()
            meter.step(bytes_this_step)
            interval_cpu_ms["step"] += (time.perf_counter() - step_t0) * 1000.0

            prof_steps_done += 1
            if (
                nsys_capturing
                and nsys_wait is not None
                and prof_steps_done >= nsys_wait + nsys_active_steps
            ):
                try:
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStop()
                    print(
                        f"[train] Nsight capture stopped @ step={global_step}",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001 - optional diagnostics
                    print(
                        f"[train] WARNING: Nsight capture stop failed: {exc}",
                        flush=True,
                    )
                finally:
                    nsys_capturing = False
                    nsys_wait = None
            if (
                torch_prof is not None
                and prof_wait is not None
                and prof_steps_done >= prof_wait + prof_active
            ):
                try:
                    torch.cuda.synchronize()
                    torch_prof.__exit__(None, None, None)
                    trace_path = Path("logs") / f"torch_profile_step{global_step}.json"
                    torch_prof.export_chrome_trace(str(trace_path))
                    print(f"[train] torch profiler trace written: {trace_path}", flush=True)
                    print(
                        torch_prof.key_averages().table(
                            sort_by="self_cpu_time_total", row_limit=30
                        ),
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"[train] WARNING: torch profiler export failed: {exc}", flush=True)
                finally:
                    torch_prof = None
                    prof_wait = None

            loss_for_step = (
                accum_loss_tensor.detach().float()
                if accum_loss_tensor is not None
                else torch.tensor(0.0, device=device)
            )
            ema_loss_tensor = (
                loss_for_step
                if ema_loss_tensor is None
                else ema_decay * ema_loss_tensor + (1.0 - ema_decay) * loss_for_step
            )
            if not validation_enabled:
                is_best_tensor = ema_loss_tensor < best_loss_tensor
                best_improved_tensor = best_improved_tensor | is_best_tensor
                best_loss_tensor = torch.minimum(best_loss_tensor, ema_loss_tensor)

            # save の判定と break を同じ値で行う。この後に来た signal は次の step で save する
            stop_now = stop.requested
            should_save = not benchmark_mode and (
                global_step % save_every == 0
                or raw_milestone_crossed
                or stop_now
                or training_done()
            )
            benchmark_done = benchmark_mode and training_done()
            need_loss_scalar = (
                global_step % log_every == 0
                or should_save
                or benchmark_done
                or args.dry_run
            )
            cur_loss = float(loss_for_step.cpu()) if need_loss_scalar else None

            if need_loss_scalar:
                assert cur_loss is not None
                cur_ema = float(ema_loss_tensor.cpu())
                cur_lr = scheduler.get_last_lr()[0]
                section_ms = collect_section_ms()
                interval_dt = max(time.perf_counter() - interval_t0, 1e-9)
                raw_target_count = int(interval_raw_targets.cpu()) if interval_raw_targets is not None else None
                cur_bytes_s = interval_bytes / interval_dt
                cur_patches_s = interval_patches / interval_dt
                bytes_per_patch = interval_bytes / interval_patches if interval_patches else 0.0
                patches_per_seq = interval_patches / interval_rows if interval_rows else 0.0
                bytes_per_seq = interval_bytes / interval_rows if interval_rows else 0.0
                frame_fill = interval_bytes / interval_frame_bytes if interval_frame_bytes else 0.0
                frame_len = interval_frame_bytes / interval_rows if interval_rows else 0.0
                short_rows = interval_short_rows / interval_rows if interval_rows else 0.0
                phase = (
                    "steady"
                    if global_step >= steady_after_steps and logs_emitted >= 2
                    else "warmup"
                )
                avg_fill_ratio = (
                    float(interval_fill_ratio_tensor.cpu()) / interval_fill_samples
                    if interval_fill_ratio_tensor is not None and interval_fill_samples > 0
                    else 1.0
                )
                denom_steps = max(interval_steps, 1)
                fwd_ms = section_ms.get("forward", 0.0) / denom_steps
                bwd_ms = section_ms.get("backward", 0.0) / denom_steps
                opt_ms = section_ms.get("optimizer", 0.0) / denom_steps
                batch_ms = interval_cpu_ms["batch_wait"] / denom_steps
                h2d_ms = interval_cpu_ms["h2d"] / denom_steps
                step_ms = interval_cpu_ms["step"] / denom_steps
                source_stats = (
                    train_loader.source_stats()
                    if hasattr(train_loader, "source_stats")
                    else None
                )
                source_byte_ratios = None
                byte_kind_bpb = None
                if byte_kind_metrics and interval_byte_kind:
                    log2 = torch.log(torch.tensor(2.0)).item()
                    byte_kind_bpb = {}
                    for name in ("ascii", "utf8_lead", "utf8_cont", "other"):
                        count_tensor = interval_byte_kind.get(f"{name}_count")
                        loss_tensor = interval_byte_kind.get(f"{name}_loss_sum")
                        count = float(count_tensor.cpu()) if count_tensor is not None else 0.0
                        loss_sum = float(loss_tensor.cpu()) if loss_tensor is not None else 0.0
                        if count > 0:
                            byte_kind_bpb[f"{name}_bpb"] = round(loss_sum / count / log2, 6)
                            byte_kind_bpb[f"{name}_count"] = int(count)
                if source_stats:
                    emitted = source_stats.get("emitted_source_bytes") or []
                    total_emitted = sum(float(v) for v in emitted)
                    if total_emitted > 0:
                        source_byte_ratios = {
                            str(name): round(float(byte_count) / total_emitted, 6)
                            for name, byte_count in zip(
                                source_stats.get("source_names") or [], emitted
                            )
                        }
                patch_text = (
                    f"patches/s={cur_patches_s:.0f} bytes/patch={bytes_per_patch:.2f} "
                    f"bytes/seq={bytes_per_seq:.0f} patches/seq={patches_per_seq:.1f} "
                    f"frame={frame_len:.0f} frame_fill={frame_fill * 100:.1f}% short_rows={short_rows * 100:.1f}% "
                    if packer is not None
                    else ""
                )
                print(
                    f"step={global_step} loss={cur_loss:.4f} ema={cur_ema:.4f} "
                    f"bytes/s={cur_bytes_s:.0f} {patch_text}"
                    f"pack_fill={avg_fill_ratio * 100:.1f}% "
                    f"fwd_ms={fwd_ms:.1f} bwd_ms={bwd_ms:.1f} opt_ms={opt_ms:.1f} "
                    f"batch_ms={batch_ms:.1f} h2d_ms={h2d_ms:.1f} step_ms={step_ms:.1f} "
                    f"phase={phase} lr={cur_lr:.2e}"
                    f"{'' if accum_schedule.is_constant else f' accum={grad_accum}'}"
                )
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "step": global_step,
                        "loss": round(cur_loss, 6),
                        "ema": round(cur_ema, 6),
                        "lr": cur_lr,
                        "grad_accum": int(grad_accum),
                        "bytes_s": round(cur_bytes_s),
                        "interval_seconds": interval_dt,
                        "interval_steps": interval_steps,
                        "raw_byte_targets": raw_target_count,
                        "consumed_raw_byte_targets": consumed["raw_byte_targets"] if track_raw_bytes else None,
                        "source_raw_counters": source_raw_counters.cpu().tolist() if track_source_raw else None,
                        "raw_byte_targets_s": raw_target_count / interval_dt if raw_target_count is not None else None,
                        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
                        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else None,
                        "patches_s": round(cur_patches_s),
                        "bytes_per_patch": round(bytes_per_patch, 6),
                        "patches_per_seq": round(patches_per_seq, 6),
                        "bytes_per_seq": round(bytes_per_seq, 3),
                        "frame_fill": round(frame_fill, 6),
                        "frame_len": round(frame_len, 1),
                        "short_rows": round(short_rows, 6),
                        "pack_fill": round(avg_fill_ratio, 6),
                        "fwd_ms": round(fwd_ms, 3),
                        "bwd_ms": round(bwd_ms, 3),
                        "opt_ms": round(opt_ms, 3),
                        "batch_ms": round(batch_ms, 3),
                        "h2d_ms": round(h2d_ms, 3),
                        "step_ms": round(step_ms, 3),
                        "phase": phase,
                        "byte_kind_bpb": byte_kind_bpb,
                        "source_byte_ratios": source_byte_ratios,
                        "source_stats": source_stats,
                        "time": time.time(),
                    }) + "\n")
                interval_t0 = time.perf_counter()
                interval_bytes = 0
                interval_raw_targets = None
                interval_steps = 0
                interval_patches = 0
                interval_rows = 0
                interval_short_rows = 0
                interval_frame_bytes = 0
                interval_fill_ratio_tensor = None
                interval_fill_samples = 0
                interval_byte_kind = {}
                logs_emitted += 1
                for key in interval_cpu_ms:
                    interval_cpu_ms[key] = 0.0
            accum_loss_tensor = None

            # best はトラッキングのみ。実保存は定期 / 中断 / 最終 step に限定する.
            # 毎 step ベスト更新で save するとディスクを食いつぶすので分離.
            if should_save:
                stop_save = stop_now
                validation_results: dict[str, float] | None = None
                is_best = (
                    bool(best_improved_tensor.cpu())
                    if not validation_enabled
                    else False
                )
                if stop_save and validation_enabled:
                    print(
                        "[train] stop checkpoint: skipping validation for fast shutdown"
                    )
                def loader_state():
                    # loader state と未消費 batch を同一瞬間のペアで取る (排他は内部 lock)
                    if cpu_prefetcher is not None:
                        return cpu_prefetcher.state_dict()
                    return (train_loader.state_dict() if hasattr(train_loader, "state_dict") else None), []

                packed_state = packed_pending = None
                if packer_prefetcher is not None:
                    (dl_state, pending_cpu), packed_state, packed_pending = packer_prefetcher.state_dict(loader_state)
                else:
                    dl_state, pending_cpu = loader_state()
                if dl_state is not None and pending_cpu:
                    dl_state["_cpu_prefetch_pending"] = pending_cpu
                if (
                    dl_state is not None
                    and cuda_prefetch
                    and isinstance(data_iter, CudaBatchPrefetcher)
                ):
                    prefetched = data_iter.state_dict()
                    if prefetched is not None:
                        dl_state["_cuda_prefetch_next_batch"] = prefetched
                if dl_state is not None and packed_state is not None:
                    dl_state["_patch_packer"] = packed_state
                    dl_state["_packed_pending"] = packed_pending

                # P0: validation開始前に、このoptimizer stepのmodel/optimizer/
                # scheduler/dataloader stateをrecovery checkpointとして確定する。
                # CUDA illegal memory access後の救済saveは安全でないため、async設定でも
                # publish完了を待ってからvalidationへ進む。
                best_loss = float(best_loss_tensor.cpu())
                validation_status = (
                    "skipped_stop"
                    if stop_save and validation_enabled
                    else "pending"
                    if validation_enabled
                    else "disabled"
                )
                recovery_meta = make_checkpoint_meta(
                    step=global_step,
                    best_value=best_loss,
                    validation_results=None,
                    validation_status=validation_status,
                )
                t0 = time.perf_counter()
                saved_dir = ckpt.save(
                    base_model,
                    optimizer,
                    scheduler,
                    dl_state,
                    recovery_meta,
                    config=effective_cfg,
                    is_best=is_best,
                    is_final=training_done(),
                    force_sync=stop_save,
                )
                ckpt.wait_for_pending_save()
                save_seconds = time.perf_counter() - t0
                print(
                    f"[train] recovery checkpoint durable @ step={global_step}"
                    f"{' (best)' if is_best else ''} in {save_seconds:.1f}s"
                )

                # P1: validationはtraining用compiled wrapperではなく、base_modelを
                # 共有する独立wrapper (既定eager) で実行する。validationがここで
                # 例外終了しても、上のrecovery checkpointは既にresume可能。
                # Background PrefetchedPacker holds base_model.entropy_model; pause
                # it so validation/sampling/probes never race with overlap packing.
                pause_ctx = packer_prefetcher.pause() if packer_prefetcher is not None else nullcontext()
                with pause_ctx:
                    if validation_enabled and not stop_save:
                        val_t0 = time.perf_counter()
                        validation_results = evaluate_validation(
                            validation_model,
                            validation_loaders,
                            device,
                            compute_dtype,
                            use_autocast,
                            int(validation_cfg.get("max_batches", 16)),
                            batch_cache=validation_batch_cache,
                            packer_factory=make_packer if packer is not None else None,
                        )
                        if observer is not None:
                            observer.validated(global_step, validation_results, validation_batch_cache,
                                               save_seconds, time.perf_counter() - val_t0)
                        mean_bpb = validation_results.get("mean_bpb")
                        if mean_bpb is None:
                            is_best = False
                            print("[val] no valid labels; best not updated")
                        else:
                            val_score = torch.tensor(
                                mean_bpb, device=device, dtype=torch.float32
                            )
                            is_best = bool((val_score < best_loss_tensor).cpu())
                            best_loss_tensor = torch.minimum(best_loss_tensor, val_score)
                            parts = " ".join(
                                f"{k}={v:.4f}"
                                for k, v in sorted(validation_results.items())
                            )
                            print(
                                f"[val] step={global_step} {parts} "
                                f"elapsed={time.perf_counter() - val_t0:.1f}s"
                            )
                        with metrics_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({
                                "step": global_step,
                                "validation": validation_results,
                                "best_metric": "validation_raw_byte_bpb_v1",
                                "time": time.time(),
                            }) + "\n")

                        best_loss = float(best_loss_tensor.cpu())
                        validated_meta = make_checkpoint_meta(
                            step=global_step,
                            best_value=best_loss,
                            validation_results=validation_results,
                            validation_status="complete",
                        )
                        ckpt.update_metadata(
                            saved_dir, validated_meta, is_best=is_best
                        )
                        print(
                            f"[train] checkpoint metadata updated @ step={global_step}"
                            f"{' (best)' if is_best else ''}"
                        )

                    best_improved_tensor = torch.tensor(False, device=device)
                    if sampling_enabled:
                        sample_at_checkpoint(saved_dir, global_step)
                    if probes_enabled:
                        probes_at_checkpoint(saved_dir, global_step)

            if stop_now:
                print("[train] stop requested, exiting cleanly.")
                break
            if args.dry_run:
                break

        finally:
            if nvtx_pushed:
                torch.cuda.nvtx.range_pop()

    if isinstance(data_iter, CudaBatchPrefetcher):
        data_iter.close()
    if packer_prefetcher is not None:
        packer_prefetcher.close()
    if cpu_prefetcher is not None:
        cpu_prefetcher.close()
    data_iter = None
    if hasattr(train_loader, "shutdown_workers"):
        train_loader.shutdown_workers()
    # 最終 prune の daemon スレッドが途中終了して checkpoint を部分削除しないよう待つ
    ckpt._await_thread()
    if device.type == "cuda":
        torch.cuda.synchronize()
        if benchmark_mode:
            print(
                "[train] benchmark_cuda_memory "
                f"peak_allocated={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB "
                f"peak_reserved={torch.cuda.max_memory_reserved() / 2**30:.2f}GiB"
            )
        model = None
        validation_model = None
        base_model = None
        optimizer = None
        scheduler = None
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except BaseException:  # noqa: BLE001 - 終了コードを揃えて os._exit へ
        traceback.print_exc()
        rc = 1
    # 通常の interpreter 終了を使わない。HF streaming (datasets + pyarrow) の途中放棄した
    # stream を終了時に破棄すると、pyarrow の I/O スレッドが読みかけの parquet range を
    # fd 閉鎖後に読んで EBADF → datasets の read_with_retries (20 回 × (5s + HF backoff
    # 23s)) を使い切るまで pyarrow の thread pool 破棄が戻らず、プロセスが ~13 分終了しない
    # (2026-09-16、patch8 A/B で再現。checkpoint/metrics は全て同期書き込み済みなので
    # 即時終了して問題ない)。
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
