from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from src.train.train import resolve_precision
from src.train.train import resolve_entropy_lm_reference
from src.train.train import adapt_config_for_device
from src.train.train import resolve_bitlinear_compute_mode
from src.train.train import pick_device
from src.train.train import byte_kind_loss_stats
from src.train.train import build_validation_model
from src.train.train import evaluate_validation
from src.train.train import CudaBatchPrefetcher
from src.train.train import ThreadedBatchPrefetcher
from src.train.train import rebase_scheduler_lr
from src.train.train import should_restore_dataloader_state
from src.train.train import prepare_cudagraph_gradient_buffers
from src.train.train import uses_cudagraph_compile
from src.train.train import parse_args
from src.train.train import _run_tuning_preflight_preserving_state
from src.train.train import _preload_resume_packed_tune
from src.train.train import configure_training_bitnet
from src.train.checkpoint import CheckpointManager


def test_step_based_resume_keeps_cumulative_consumed_bytes(tmp_path, monkeypatch):
    import json
    import yaml
    from src.train.train import main

    corpus = tmp_path / "corpus.txt"
    corpus.write_bytes(b"abcdefgh" * 16)
    first = tmp_path / "first"
    resumed = tmp_path / "resumed"
    config = {
        "seed": 42,
        "model": {"arch": "byte_lm", "hidden_size": 16, "num_heads": 2, "num_kv_heads": 1,
                  "intermediate_size": 32, "num_hidden_layers": 1, "max_bytes": 16, "bitnet": False},
        "data": {"source": f"file:{corpus}", "context_length": 8, "packing": "concat",
                 "num_workers": 0, "pin_memory": False},
        "optim": {"optimizer": "adamw", "state_precision": "fp32", "lr": 0.001,
                  "scheduler": "wsd", "total_steps": 2, "warmup_steps": 0, "grad_clip": 1.0},
        "speed": {"device": "cpu", "precision": "fp32", "torch_compile": False,
                  "micro_batch_size": 1, "grad_accum_steps": 1, "cpu_prefetch_depth": 0},
        "checkpoint": {"dir": str(first), "save_every_steps": 1, "async_save": False},
        "logging": {"log_every_steps": 1}, "validation": {"enabled": False},
        "sampling": {"enabled": False},
    }
    path = tmp_path / "pilot.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(path), "--dry-run"])
    assert main() == 0
    checkpoint = first / "step_0000000001"
    assert json.loads((checkpoint / "meta.json").read_text())["extra"]["consumed_bytes"] == 8
    config["checkpoint"]["dir"] = str(resumed)
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(path), "--resume", str(checkpoint)])
    assert main() == 0
    meta = json.loads((resumed / "step_0000000002" / "meta.json").read_text())
    assert meta["global_step"] == 2
    assert meta["extra"]["consumed_bytes"] == 16


def test_training_bitnet_initialization_enables_requested_cache(capsys):
    from src.model.bitlinear import BitLinear

    model = torch.nn.Sequential(BitLinear(32, 32))
    refresh, keys = configure_training_bitnet(model, torch.device("cpu"), {
        "speed": {"bitlinear_fp8": "off", "bitnet_weight_cache": "full",
                  "bitnet_weight_cache_min_numel": 0},
    })
    assert model[0].training_weight_cache_enabled
    assert refresh(model) == 1
    assert keys is None
    assert "cached_layers=1/1" in capsys.readouterr().out


def test_training_bitnet_import_failure_is_not_silently_ignored(monkeypatch):
    import src.model.bitlinear as bitlinear

    monkeypatch.delattr(bitlinear, "install_arbor_projection_fusions")
    with pytest.raises(ImportError, match="install_arbor_projection_fusions"):
        configure_training_bitnet(torch.nn.Linear(2, 2), torch.device("cpu"), {})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_training_initialization_runs_requested_ternary_and_cache_refresh():
    from src.model.bitlinear import BitLinear
    from src.train.optim import AdamWFP32

    model = torch.nn.Sequential(BitLinear(32, 32)).to(device="cuda", dtype=torch.bfloat16)
    refresh, keys = configure_training_bitnet(model, torch.device("cuda"), {
        "speed": {"bitlinear_fp8": "ternary", "bitnet_weight_cache": "full",
                  "bitnet_weight_cache_min_numel": 0},
    })
    assert model[0]._fp8_mode == "ternary"
    assert model[0]._train_w_packed is not None
    assert keys is None
    opt = AdamWFP32(model.parameters(), lr=0.01, backend="triton")
    for _ in range(2):
        x = torch.randn(32, 32, device="cuda", dtype=torch.bfloat16)
        loss = model(x).float().square().mean()
        loss.backward()
        opt.step()
        assert refresh(model) == 1
        opt.zero_grad(set_to_none=True)
        assert torch.isfinite(loss)


def test_parse_args_accepts_positive_benchmark_steps(monkeypatch, tmp_path):
    config = tmp_path / "config.yaml"
    monkeypatch.setattr(
        sys,
        "argv",
        ["train", "--config", str(config), "--benchmark-steps", "120"],
    )

    args = parse_args()

    assert args.config == config
    assert args.benchmark_steps == 120
    assert not args.dry_run


@pytest.mark.parametrize("steps", ["0", "-1"])
def test_parse_args_rejects_nonpositive_benchmark_steps(monkeypatch, tmp_path, steps):
    monkeypatch.setattr(
        sys,
        "argv",
        ["train", "--config", str(tmp_path / "config.yaml"), "--benchmark-steps", steps],
    )

    with pytest.raises(SystemExit) as exc_info:
        parse_args()

    assert exc_info.value.code == 2


def test_parse_args_rejects_benchmark_steps_with_dry_run(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--config",
            str(tmp_path / "config.yaml"),
            "--benchmark-steps",
            "1",
            "--dry-run",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        parse_args()

    assert exc_info.value.code == 2


def test_resolve_precision_accepts_supported_modes():
    assert resolve_precision("bf16") == (torch.bfloat16, True)
    assert resolve_precision("fp16") == (torch.float16, True)
    assert resolve_precision("fp32") == (torch.float32, False)


def test_resolve_precision_rejects_unknown_mode():
    with pytest.raises(ValueError, match="speed.precision"):
        resolve_precision("int4")


def test_resolve_precision_bf8_is_explicit_error_not_silent():
    with pytest.raises(ValueError, match="bf8"):
        resolve_precision("bf8")


@pytest.mark.parametrize("value", [True, False])
def test_speed_autocast_is_removed(value):
    with pytest.raises(ValueError, match="speed.autocast は廃止"):
        adapt_config_for_device({"speed": {"autocast": value}}, torch.device("cpu"))


@pytest.mark.parametrize("device", ["cuda", "mps", "cpu"])
def test_adaptation_does_not_change_config(device):
    cfg = {
        "model": {"gradient_checkpointing": False},
        "optim": {"optimizer": "adamw", "state_precision": "fp32"},
        "speed": {"micro_batch_size": 2, "grad_accum_steps": [[0, 8], [1000, 32]]},
        "validation": {"micro_batch_size": 2},
    }
    assert adapt_config_for_device(cfg, torch.device(device)) == cfg


def test_attention_auto_is_rejected_instead_of_falling_back():
    cfg = {
        "model": {"global_attn_impl": "auto"},
        "speed": {"torch_compile": True},
    }
    with pytest.raises(ValueError, match="auto/fallback"):
        adapt_config_for_device(cfg, torch.device("cuda"))


def test_flex_without_compile_is_error():
    cfg = {
        "model": {"global_attn_impl": "flex"},
        "speed": {"torch_compile": False},
    }
    with pytest.raises(ValueError, match="torch_compile=true"):
        adapt_config_for_device(cfg, torch.device("cuda"))


def test_flex_on_non_cuda_is_error():
    cfg = {
        "model": {"global_attn_impl": "flex"},
        "speed": {"torch_compile": True},
    }
    with pytest.raises(ValueError, match="CUDA専用"):
        adapt_config_for_device(cfg, torch.device("cpu"))


def test_fp8_on_non_cuda_is_error():
    cfg = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {"bitlinear_fp8": "bwd"},
    }
    with pytest.raises(ValueError, match="CUDA専用"):
        adapt_config_for_device(cfg, torch.device("cpu"))


def test_bitlinear_compute_mode_canonical_and_legacy_alias():
    assert resolve_bitlinear_compute_mode({}) == "off"
    assert resolve_bitlinear_compute_mode(
        {"bitlinear_compute_mode": "ternary"}
    ) == "ternary"
    assert resolve_bitlinear_compute_mode({"bitlinear_fp8": "ternary"}) == "ternary"
    assert resolve_bitlinear_compute_mode({"bitlinear_compute_mode": False}) == "off"
    assert resolve_bitlinear_compute_mode({"bitlinear_fp8": False}) == "off"
    assert resolve_bitlinear_compute_mode(
        {"bitlinear_compute_mode": "native"}
    ) == "int8"
    assert resolve_bitlinear_compute_mode({"bitlinear_fp8": "native"}) == "int8"
    assert (
        resolve_bitlinear_compute_mode(
            {"bitlinear_compute_mode": "int8", "bitlinear_fp8": "native"}
        )
        == "int8"
    )


def test_bitlinear_compute_mode_conflicting_dual_keys_are_rejected():
    with pytest.raises(ValueError, match="conflicting speed.bitlinear_compute_mode"):
        resolve_bitlinear_compute_mode(
            {"bitlinear_compute_mode": "ternary", "bitlinear_fp8": "off"}
        )

    with pytest.raises(ValueError, match="conflicting speed.bitlinear_compute_mode"):
        adapt_config_for_device(
            {
                "model": {"global_attn_impl": "sdpa"},
                "speed": {
                    "bitlinear_compute_mode": "ternary",
                    "bitlinear_fp8": "bwd",
                },
            },
            torch.device("cuda"),
        )


def test_unknown_bitlinear_compute_mode_is_error():
    with pytest.raises(ValueError, match="bitlinear_compute_mode"):
        resolve_bitlinear_compute_mode({"bitlinear_compute_mode": "guess"})


def test_adapt_config_canonicalizes_legacy_compute_mode():
    cfg = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {"bitlinear_fp8": "native"},
    }
    resolved = adapt_config_for_device(cfg, torch.device("cuda"))
    assert resolved["speed"]["bitlinear_compute_mode"] == "int8"


def test_training_bitnet_initialization_uses_canonical_compute_mode(capsys):
    from src.model.bitlinear import BitLinear

    model = torch.nn.Sequential(BitLinear(32, 32))
    refresh, keys = configure_training_bitnet(model, torch.device("cpu"), {
        "speed": {
            "bitlinear_compute_mode": "off",
            "bitnet_weight_cache": "full",
            "bitnet_weight_cache_min_numel": 0,
        },
    })
    assert model[0].training_weight_cache_enabled
    assert refresh(model) == 1
    assert keys is None
    out = capsys.readouterr().out
    assert "bitlinear_compute_mode=off" in out
    assert "bitlinear_fp8=" not in out


def test_unknown_int8_backend_is_error():
    cfg = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {"bitlinear_int8_backend": "cutlass"},
    }
    with pytest.raises(ValueError, match="bitlinear_int8_backend"):
        adapt_config_for_device(cfg, torch.device("cuda"))


def test_unknown_ternary_backend_is_error():
    cfg = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {"bitlinear_ternary_backend": "multiply_free"},
    }
    with pytest.raises(ValueError, match="bitlinear_ternary_backend"):
        adapt_config_for_device(cfg, torch.device("cuda"))


def test_kmajor_ternary_backend_alias_is_normalized():
    cfg = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {"bitlinear_ternary_backend": "kmajor"},
    }
    resolved = adapt_config_for_device(cfg, torch.device("cuda"))
    assert resolved["speed"]["bitlinear_ternary_backend"] == "kmajor_current"


def test_decode_v2_ternary_backend_alias_is_normalized():
    cfg = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {"bitlinear_ternary_backend": "decode_v2"},
    }
    resolved = adapt_config_for_device(cfg, torch.device("cuda"))
    assert resolved["speed"]["bitlinear_ternary_backend"] == "kmajor_single_dot"


def test_unknown_ternary_tuning_mode_is_error():
    cfg = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {"bitlinear_ternary_tuning": "guess"},
    }
    with pytest.raises(ValueError, match="bitlinear_ternary_tuning"):
        adapt_config_for_device(cfg, torch.device("cuda"))


def test_fixed_ternary_tuning_requires_and_validates_tile():
    missing = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {"bitlinear_ternary_tuning": "fixed"},
    }
    with pytest.raises(ValueError, match="requires.*fixed_tile"):
        adapt_config_for_device(missing, torch.device("cuda"))

    invalid = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {
            "bitlinear_ternary_tuning": "fixed",
            "bitlinear_ternary_fixed_tile": "64,64",
        },
    }
    with pytest.raises(ValueError, match="invalid.*fixed_tile"):
        adapt_config_for_device(invalid, torch.device("cuda"))

    valid = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {
            "bitlinear_ternary_tuning": "fixed",
            "bitlinear_ternary_fixed_tile": "64,64,32,4,3",
        },
    }
    resolved = adapt_config_for_device(valid, torch.device("cuda"))
    assert resolved["speed"]["bitlinear_ternary_tuning"] == "fixed"


def test_ternary_execution_path_is_validated_against_tuning_mode():
    invalid = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {"bitlinear_ternary_execution": "graph_break"},
    }
    with pytest.raises(ValueError, match="bitlinear_ternary_execution"):
        adapt_config_for_device(invalid, torch.device("cuda"))

    raw_auto = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {
            "bitlinear_ternary_execution": "raw",
            "bitlinear_ternary_tuning": "auto",
        },
    }
    with pytest.raises(ValueError, match="execution=raw.*tuning=fixed"):
        adapt_config_for_device(raw_auto, torch.device("cuda"))

    raw_fixed = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {
            "bitlinear_ternary_execution": "raw",
            "bitlinear_ternary_tuning": "fixed",
            "bitlinear_ternary_fixed_tile": "64,64,32,4,3",
        },
    }
    resolved = adapt_config_for_device(raw_fixed, torch.device("cuda"))
    assert resolved["speed"]["bitlinear_ternary_execution"] == "raw"

    legacy_raw = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {
            "bitlinear_ternary_execution": "legacy_raw",
            "bitlinear_ternary_tuning": "off",
        },
    }
    resolved = adapt_config_for_device(legacy_raw, torch.device("cuda"))
    assert resolved["speed"]["bitlinear_ternary_execution"] == "legacy_raw"

    legacy_raw["speed"]["bitlinear_ternary_tuning"] = False
    resolved = adapt_config_for_device(legacy_raw, torch.device("cuda"))
    assert resolved["speed"]["bitlinear_ternary_tuning"] == "off"

    raw_plan_without_cache = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {
            "bitlinear_ternary_execution": "raw_plan",
            "bitlinear_ternary_tuning_cache": False,
        },
    }
    with pytest.raises(ValueError, match="raw_plan requires cache"):
        adapt_config_for_device(raw_plan_without_cache, torch.device("cuda"))

    raw_plan_without_auto = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {
            "bitlinear_ternary_execution": "raw_plan",
            "bitlinear_ternary_tuning": "off",
        },
    }
    with pytest.raises(ValueError, match="raw_plan requires.*tuning=auto"):
        adapt_config_for_device(raw_plan_without_auto, torch.device("cuda"))

    wrong_legacy_backend = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {
            "bitlinear_ternary_backend": "kmajor_single_dot",
            "bitlinear_ternary_execution": "legacy_custom_op",
        },
    }
    with pytest.raises(ValueError, match="legacy_custom_op requires"):
        adapt_config_for_device(wrong_legacy_backend, torch.device("cuda"))

    wrong_legacy_tuning = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {
            "bitlinear_ternary_backend": "dot_current",
            "bitlinear_ternary_execution": "legacy_raw",
            "bitlinear_ternary_tuning": "fixed",
            "bitlinear_ternary_fixed_tile": "64,64,32,4,3",
        },
    }
    with pytest.raises(ValueError, match="legacy_raw requires.*tuning=off"):
        adapt_config_for_device(wrong_legacy_tuning, torch.device("cuda"))


def test_unknown_ternary_wgrad_backend_is_error():
    cfg = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {"bitlinear_ternary_wgrad_backend": "bf16"},
    }
    with pytest.raises(ValueError, match="bitlinear_ternary_wgrad_backend"):
        adapt_config_for_device(cfg, torch.device("cuda"))


@pytest.mark.parametrize("compile_mode", ["reduce-overhead", "max-autotune"])
def test_cuda_graph_compile_modes_allow_gradient_accumulation(compile_mode):
    cfg = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {
            "torch_compile": True,
            "compile_mode": compile_mode,
            "grad_accum_steps": 16,
        },
    }
    assert adapt_config_for_device(cfg, torch.device("cuda")) == cfg
    assert uses_cudagraph_compile(cfg["speed"])


@pytest.mark.parametrize("compile_mode", ["default", "max-autotune-no-cudagraphs"])
def test_non_cudagraph_compile_modes_allow_gradient_accumulation(compile_mode):
    cfg = {
        "model": {"global_attn_impl": "sdpa"},
        "speed": {
            "torch_compile": True,
            "compile_mode": compile_mode,
            "grad_accum_steps": 16,
        },
    }
    assert adapt_config_for_device(cfg, torch.device("cuda")) == cfg
    assert not uses_cudagraph_compile(cfg["speed"])


def test_cudagraph_gradient_buffers_are_persistent_and_reused():
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 3, bias=False),
        torch.nn.Linear(3, 2, bias=False),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    count, num_bytes, fused = prepare_cudagraph_gradient_buffers(model, optimizer)
    parameters = list(model.parameters())
    assert fused == 0
    pointers = [parameter.grad.data_ptr() for parameter in parameters]

    assert count == len(parameters)
    assert num_bytes == sum(
        parameter.numel() * parameter.element_size() for parameter in parameters
    )
    assert all(torch.count_nonzero(parameter.grad) == 0 for parameter in parameters)

    for parameter in parameters:
        parameter.grad.fill_(1)
    optimizer.zero_grad(set_to_none=False)

    assert [parameter.grad.data_ptr() for parameter in parameters] == pointers
    assert all(torch.count_nonzero(parameter.grad) == 0 for parameter in parameters)
    assert prepare_cudagraph_gradient_buffers(model, optimizer) == (0, 0, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cudagraph_gradient_accumulation_reuses_external_buffers_cuda():
    torch.manual_seed(0)
    model = torch.nn.Linear(16, 16, bias=False).cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    prepare_cudagraph_gradient_buffers(model, optimizer)
    grad_pointers = [parameter.grad.data_ptr() for parameter in model.parameters()]
    compiled = torch.compile(model, mode="reduce-overhead")

    for _ in range(3):
        for _ in range(3):
            torch.compiler.cudagraph_mark_step_begin()
            compiled(torch.randn(8, 16, device="cuda")).square().mean().backward()
        torch.cuda.synchronize()
        assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())
        optimizer.step()
        optimizer.zero_grad(set_to_none=False)
        assert [parameter.grad.data_ptr() for parameter in model.parameters()] == grad_pointers


def test_validation_model_is_eager_and_separate_from_training_wrapper_by_default():
    base = torch.nn.Linear(4, 4)
    train_wrapper = object()

    val_model = build_validation_model(
        base,
        {"enabled": True, "torch_compile": False},
        torch.device("cuda"),
    )

    assert val_model is base
    assert val_model is not train_wrapper


def test_validation_model_uses_independent_compile_mode(monkeypatch):
    base = torch.nn.Linear(4, 4)
    calls = []
    wrapper = torch.nn.Sequential(base)

    def fake_compile(model, *, mode):
        calls.append((model, mode))
        return wrapper

    monkeypatch.setattr(torch, "compile", fake_compile)
    val_model = build_validation_model(
        base,
        {"enabled": True, "torch_compile": True, "compile_mode": "default"},
        torch.device("cuda"),
    )

    assert val_model is wrapper
    assert calls == [(base, "default")]


def test_validation_model_rejects_unknown_compile_mode():
    with pytest.raises(ValueError, match="validation.compile_mode"):
        build_validation_model(
            torch.nn.Linear(4, 4),
            {"enabled": True, "torch_compile": True, "compile_mode": "turbo"},
            torch.device("cuda"),
        )


def test_validation_exception_restores_shared_base_model_training_state():
    class FailingModel(torch.nn.Module):
        def forward(self, input_ids):
            raise RuntimeError("validation failure")

    model = FailingModel().train()
    loaders = {
        "unit": [
            {
                "input_ids": torch.ones(1, 4, dtype=torch.long),
                "labels": torch.ones(1, 4, dtype=torch.long),
            }
        ]
    }

    with pytest.raises(RuntimeError, match="validation failure"):
        evaluate_validation(
            model,
            loaders,
            torch.device("cpu"),
            torch.float32,
            False,
            1,
        )

    assert model.training


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_compiled_train_eager_validation_compiled_train_cuda():
    """train wrapper→eager validation→同じtrain wrapper復帰のCUDA回帰テスト."""
    from src.model.arbor import ArborConfig, ArborModel
    from src.model.bitlinear import (
        configure_bitlinear_training_cache,
        install_arbor_projection_fusions,
        refresh_bitlinear_training_cache,
        set_bitlinear_fp8_mode,
        set_bitlinear_int8_backend,
    )

    cfg = ArborConfig.from_dict(
        {
            "vocab_size": 260,
            "patch_size": 4,
            "max_bytes": 64,
            "hidden_size": 32,
            "num_heads": 4,
            "num_kv_heads": 2,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "local_hidden_size": 32,
            "local_num_heads": 2,
            "local_num_kv_heads": 2,
            "local_intermediate_size": 32,
            "num_local_encoder_layers": 1,
            "num_local_decoder_layers": 1,
        }
    )
    base = ArborModel(cfg).to(device="cuda", dtype=torch.bfloat16).train()
    install_arbor_projection_fusions(base)
    set_bitlinear_int8_backend("auto")
    set_bitlinear_fp8_mode(base, "int8")
    configure_bitlinear_training_cache(
        base,
        enabled="full",
        grad_accum_steps=1,
        max_cache_gib=0.1,
        min_numel=0,
    )
    train_model = torch.compile(base, mode="default")
    val_model = build_validation_model(
        base,
        {"enabled": True, "torch_compile": False},
        torch.device("cuda"),
    )
    assert val_model is base
    optimizer = torch.optim.AdamW(base.parameters(), lr=1e-4)
    x = torch.randint(4, 260, (1, 64), device="cuda")

    def train_step():
        optimizer.zero_grad(set_to_none=True)
        logits = train_model(x).logits
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.size(-1)),
            x[:, 1:].reshape(-1),
        )
        loss.backward()
        optimizer.step()
        refresh_bitlinear_training_cache(base)
        return loss.detach()

    before = train_step()
    val_batch = {"input_ids": x.cpu(), "labels": x.cpu()}
    results = evaluate_validation(
        val_model,
        {"unit": [val_batch]},
        torch.device("cuda"),
        torch.bfloat16,
        True,
        1,
    )
    after = train_step()

    assert torch.isfinite(before)
    assert torch.isfinite(after)
    assert torch.isfinite(torch.tensor(results["mean_bpb"]))
    assert base.training


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cudagraph_train_does_not_rerecord_after_cache_refresh_cuda():
    """optimizer step + cache 更新後も CUDA Graph を再 capture しない回帰テスト.

    low-bit cache buffer は compiled forward/backward の static input。
    毎 update で address が変わると CUDA Graph Trees が forward/backward を
    再 capture し、その間 GPU がほぼ idle になる (実 run で 1 update 約 440ms)。
    """
    from torch._inductor import cudagraph_trees

    from src.model.arbor import ArborConfig, ArborModel
    from src.model.bitlinear import (
        configure_bitlinear_training_cache,
        install_arbor_projection_fusions,
        refresh_bitlinear_training_cache,
        set_bitlinear_fp8_mode,
        set_bitlinear_int8_backend,
    )

    cfg = ArborConfig.from_dict(
        {
            "vocab_size": 260,
            "patch_size": 4,
            "max_bytes": 64,
            "hidden_size": 32,
            "num_heads": 4,
            "num_kv_heads": 2,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "local_hidden_size": 32,
            "local_num_heads": 2,
            "local_num_kv_heads": 2,
            "local_intermediate_size": 32,
            "num_local_encoder_layers": 1,
            "num_local_decoder_layers": 1,
        }
    )
    torch._dynamo.reset()
    base = ArborModel(cfg).to(device="cuda", dtype=torch.bfloat16).train()
    install_arbor_projection_fusions(base)
    set_bitlinear_int8_backend("auto")
    set_bitlinear_fp8_mode(base, "int8")
    configure_bitlinear_training_cache(
        base,
        enabled="full",
        grad_accum_steps=1,
        max_cache_gib=0.1,
        min_numel=0,
    )
    train_model = torch.compile(base, mode="reduce-overhead")
    optimizer = torch.optim.AdamW(base.parameters(), lr=1e-3)
    prepare_cudagraph_gradient_buffers(base, optimizer)
    x = torch.randint(4, 260, (1, 64), device="cuda")

    def train_step():
        torch.compiler.cudagraph_mark_step_begin()
        logits = train_model(x).logits
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.size(-1)),
            x[:, 1:].reshape(-1),
        )
        loss.backward()
        optimizer.step()
        refresh_bitlinear_training_cache(base)
        optimizer.zero_grad(set_to_none=False)
        return loss.detach().clone()

    # warmup → record の 2 step を経て replay に入る
    losses = [train_step() for _ in range(3)]
    manager = cudagraph_trees.get_manager(
        torch.cuda.current_device(), create_if_none_exists=False
    )
    assert manager is not None
    recorded_before = next(manager.graph_counter)
    rerecord_before = manager.debug_fail_counter
    for _ in range(4):
        losses.append(train_step())
    torch.cuda.synchronize()
    assert manager.debug_fail_counter == rerecord_before
    # graph_counter は itertools.count なので、参照のたびに 1 進む
    assert next(manager.graph_counter) == recorded_before + 1
    assert sum(
        count for per_fn in manager.num_rerecord.values() for count in per_fn.values()
    ) == 0
    assert all(torch.isfinite(loss) for loss in losses)
    torch._dynamo.reset()


def test_entropy_model_config_is_loaded_from_single_reference(tmp_path):
    entropy_path = tmp_path / "entropy_lm.yaml"
    entropy_path.write_text(
        """
model:
  arch: byte_lm
  vocab_size: 260
  hidden_size: 128
checkpoint:
  dir: ./checkpoints/entropy_lm
"""
    )
    arbor_path = tmp_path / "arbor.yaml"
    arbor_path.write_text("")
    cfg = {
        "entropy_lm_config": "entropy_lm.yaml",
        "model": {"patching_mode": "entropy", "bitnet": True},
    }

    resolved = resolve_entropy_lm_reference(cfg, arbor_path)

    assert resolved["model"]["bitnet"] is True
    assert resolved["model"]["entropy_model"] == {
        "vocab_size": 260,
        "hidden_size": 128,
    }
    from pathlib import Path
    assert Path(resolved["model"]["entropy_model_ckpt"]) == Path("checkpoints/entropy_lm/latest")
    assert "entropy_model" not in cfg["model"]


def test_entropy_inline_model_and_reference_cannot_be_double_managed(tmp_path):
    cfg = {
        "entropy_lm_config": "entropy_lm.yaml",
        "model": {
            "patching_mode": "entropy",
            "entropy_model": {"hidden_size": 128},
        },
    }
    with pytest.raises(ValueError, match="二重管理は禁止"):
        resolve_entropy_lm_reference(cfg, tmp_path / "arbor.yaml")


def test_pick_device_does_not_fallback_from_explicit_mps(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_built", lambda: True)

    with pytest.raises(RuntimeError, match="暗黙フォールバック"):
        pick_device("mps")


def test_pick_device_binds_torchrun_process_to_local_rank(monkeypatch):
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    bound: list[int] = []
    monkeypatch.setattr(torch.cuda, "set_device", bound.append)

    assert pick_device("cuda") == torch.device("cuda", 1)
    assert bound == [1]


def test_pick_device_rejects_incomplete_torchrun_environment(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    with pytest.raises(RuntimeError, match="LOCAL_RANK"):
        pick_device("cuda")


def test_tuning_preflight_restores_rng_buffers_grads_and_mode():
    class PreflightModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1)
            self.register_buffer("counter", torch.zeros(()))

        def forward(self, input_ids):
            self.counter.add_(1)
            logits = self.linear(input_ids.float().unsqueeze(-1))
            return SimpleNamespace(logits=logits)

    model = PreflightModel().eval()
    model.linear.weight.grad = torch.full_like(model.linear.weight, 7)
    rng_before = torch.get_rng_state().clone()

    metrics = _run_tuning_preflight_preserving_state(
        model, torch.device("cpu"), micro_batch=2, context=3, vocab=10
    )

    assert metrics["peak_allocated_bytes"] == 0
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert model.training is False
    assert model.counter.item() == 0
    assert torch.equal(model.linear.weight.grad, torch.full_like(model.linear.weight, 7))
    assert model.linear.bias.grad is None


def _make_resume_checkpoint(tmp_path, *, extra):
    import json

    ckpt = CheckpointManager(tmp_path)
    step_dir = tmp_path / "step_0000000001"
    step_dir.mkdir()
    (step_dir / "meta.json").write_text(
        json.dumps({"global_step": 1, "extra": extra}), encoding="utf-8"
    )
    return ckpt, step_dir


def test_resume_packed_tune_missing_metadata_falls_back(capsys, monkeypatch, tmp_path):
    ckpt, step_dir = _make_resume_checkpoint(tmp_path, extra={"git": {}})
    preload_calls = []
    monkeypatch.setattr(
        "src.train.train.preload_packed_tune_checkpoint_payload",
        lambda **kwargs: preload_calls.append(kwargs) or 0,
    )

    result = _preload_resume_packed_tune(
        ckpt, str(step_dir), torch.device("cuda"), {"bitlinear_ternary_tuning": "auto"}
    )

    assert result is None
    assert preload_calls == []
    assert "no packed ternary tuning metadata" in capsys.readouterr().out


def test_resume_packed_tune_compatible_entries_skip(capsys, monkeypatch, tmp_path):
    ckpt, step_dir = _make_resume_checkpoint(
        tmp_path, extra={"packed_ternary_tuning": {"entries": [{"fingerprint": {}}]}}
    )
    monkeypatch.setattr(
        "src.train.train.preload_packed_tune_checkpoint_payload",
        lambda *args, **kwargs: 3,
    )

    result = _preload_resume_packed_tune(
        ckpt, str(step_dir), torch.device("cuda"), {"bitlinear_ternary_tuning": "auto"}
    )

    assert result == 3
    assert "resume skip/reuse compatible packed ternary tuning entries=3" in capsys.readouterr().out


def test_resume_packed_tune_incompatible_entries_fallback(capsys, monkeypatch, tmp_path):
    ckpt, step_dir = _make_resume_checkpoint(
        tmp_path, extra={"packed_ternary_tuning": {"entries": [{"fingerprint": {}}]}}
    )
    monkeypatch.setattr(
        "src.train.train.preload_packed_tune_checkpoint_payload",
        lambda *args, **kwargs: 0,
    )

    result = _preload_resume_packed_tune(
        ckpt, str(step_dir), torch.device("cuda"), {"bitlinear_ternary_tuning": "auto"}
    )

    assert result == 0
    assert "incompatible with current GPU/software" in capsys.readouterr().out


def test_should_restore_dataloader_state_when_data_config_matches():
    data_cfg = {
        "sources": [{"path": "dataset-a", "weight": 1.0}],
        "context_length": 128,
        "micro_batch_size": 2,
    }

    assert should_restore_dataloader_state(data_cfg, dict(data_cfg))


def test_should_not_restore_dataloader_state_when_data_config_changed():
    saved_data_cfg = {
        "sources": [{"path": "dataset-a", "weight": 1.0}],
        "context_length": 128,
        "micro_batch_size": 2,
    }
    current_data_cfg = {
        "sources": [
            {"path": "dataset-a", "weight": 0.5},
            {"path": "dataset-b", "weight": 0.5},
        ],
        "context_length": 128,
        "micro_batch_size": 2,
    }

    assert not should_restore_dataloader_state(saved_data_cfg, current_data_cfg)


def test_byte_kind_loss_stats_groups_utf8_classes():
    labels = torch.tensor([[ord("A") + 4, 0xE3 + 4, 0x81 + 4, 0xF8 + 4, -100]])
    losses = torch.tensor([1.0, 2.0, 3.0, 4.0, 99.0])

    stats = byte_kind_loss_stats(losses, labels)

    assert stats["ascii_count"] == 1.0
    assert stats["ascii_loss_sum"] == 1.0
    assert stats["utf8_lead_count"] == 1.0
    assert stats["utf8_lead_loss_sum"] == 2.0
    assert stats["utf8_cont_count"] == 1.0
    assert stats["utf8_cont_loss_sum"] == 3.0
    assert stats["other_count"] == 1.0
    assert stats["other_loss_sum"] == 4.0


def test_rebase_scheduler_lr_preserves_step_but_changes_base_lr():
    p = torch.nn.Parameter(torch.ones(()))
    opt = torch.optim.SGD([p], lr=8.0e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 0.5)

    opt.step()
    sched.step()
    old_sched_state = sched.state_dict()
    old_opt_state = opt.state_dict()

    opt2 = torch.optim.SGD([torch.nn.Parameter(torch.ones(()))], lr=2.0e-4)
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda step: 0.5)
    opt2.load_state_dict(old_opt_state)
    sched2.load_state_dict(old_sched_state)

    assert sched2.base_lrs == [8.0e-4]
    lrs = rebase_scheduler_lr(opt2, sched2, 2.0e-4)

    assert sched2.last_epoch == old_sched_state["last_epoch"]
    assert sched2.base_lrs == [2.0e-4]
    assert lrs == [1.0e-4]
    assert opt2.param_groups[0]["lr"] == pytest.approx(1.0e-4)
    assert sched2.get_last_lr() == [1.0e-4]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_batch_prefetcher_moves_tensor_batches_to_device():
    batches = iter([
        {
            "input_ids": torch.ones(2, 4, dtype=torch.long),
            "labels": torch.zeros(2, 4, dtype=torch.long),
        },
        {
            "input_ids": torch.full((2, 4), 2, dtype=torch.long),
            "labels": torch.full((2, 4), 3, dtype=torch.long),
        }
    ])
    prefetcher = CudaBatchPrefetcher(batches, torch.device("cuda"))

    batch = next(prefetcher)
    assert batch["input_ids"].device.type == "cuda"
    assert batch["labels"].device.type == "cuda"
    state = prefetcher.state_dict()
    assert state["input_ids"].device.type == "cpu"
    resumed = CudaBatchPrefetcher(iter([]), torch.device("cuda"), initial_batch=state)
    resumed_batch = next(resumed)
    assert resumed_batch["input_ids"].device.type == "cuda"
    assert resumed_batch["input_ids"].cpu().tolist() == [[2, 2, 2, 2], [2, 2, 2, 2]]
    with pytest.raises(StopIteration):
        next(resumed)


class _FakeStatefulLoader:
    """順序付き batch 供給 + state_dict/load_state_dict を持つ streaming loader の代役."""

    def __init__(self, n: int = 100):
        self.n = n
        self.pos = 0

    def __iter__(self):
        while self.pos < self.n:
            item = {"input_ids": torch.tensor([self.pos])}
            self.pos += 1
            yield item

    def state_dict(self):
        return {"pos": self.pos}

    def load_state_dict(self, state):
        self.pos = state["pos"]


def _drain(iterator, k):
    return [int(next(iterator)["input_ids"][0]) for _ in range(k)]


def test_threaded_batch_prefetcher_preserves_order_and_exhausts():
    loader = _FakeStatefulLoader(n=10)
    pf = ThreadedBatchPrefetcher(loader, depth=3)
    assert _drain(pf, 10) == list(range(10))
    with pytest.raises(StopIteration):
        next(pf)
    pf.close()


def test_threaded_batch_prefetcher_exact_resume_roundtrip():
    loader = _FakeStatefulLoader(n=50)
    pf = ThreadedBatchPrefetcher(loader, depth=4)
    consumed = _drain(pf, 7)
    # checkpoint: loader state と未消費 batch を同一瞬間のペアで取得
    state, pending = pf.state_dict()
    pf.close()
    assert consumed == list(range(7))
    # resume: 新しい loader に state を戻し、pending を先に replay する
    loader2 = _FakeStatefulLoader(n=50)
    loader2.load_state_dict(state)
    pf2 = ThreadedBatchPrefetcher(loader2, depth=4, initial_batches=pending)
    rest = _drain(pf2, 43)
    pf2.close()
    # 欠落も重複もなく元の続き
    assert consumed + rest == list(range(50))


def test_threaded_batch_prefetcher_replays_initial_batches_first():
    loader = _FakeStatefulLoader(n=5)
    loader.pos = 2  # state 上は 0,1 消費済み
    pending = [{"input_ids": torch.tensor([0])}, {"input_ids": torch.tensor([1])}]
    pf = ThreadedBatchPrefetcher(loader, depth=2, initial_batches=pending)
    assert _drain(pf, 5) == [0, 1, 2, 3, 4]
    pf.close()


def test_threaded_batch_prefetcher_propagates_source_exception():
    class _Boom:
        def __iter__(self):
            yield {"input_ids": torch.tensor([0])}
            raise RuntimeError("source failed")

    pf = ThreadedBatchPrefetcher(_Boom(), depth=2)
    assert _drain(pf, 1) == [0]
    with pytest.raises(RuntimeError, match="source failed"):
        next(pf)
    pf.close()


def test_threaded_batch_prefetcher_close_unblocks_full_buffer():
    loader = _FakeStatefulLoader(n=1000)
    pf = ThreadedBatchPrefetcher(loader, depth=2)
    _drain(pf, 3)
    pf.close()  # worker が buffer 満杯待ちでも deadlock しない
    assert not pf._thread.is_alive()


def test_resolve_param_dtype():
    import torch

    from src.train.train import resolve_param_dtype

    assert resolve_param_dtype(None, torch.bfloat16) is torch.bfloat16      # 未指定は純 bf16
    assert resolve_param_dtype("fp32", torch.bfloat16) is torch.float32     # fp32 保持 + bf16 計算
    assert resolve_param_dtype("bf16", torch.bfloat16) is torch.bfloat16
    with pytest.raises(ValueError):
        resolve_param_dtype("bf16", torch.float32)                          # 計算より低精度は不可
    with pytest.raises(ValueError):
        resolve_param_dtype("int8", torch.bfloat16)


def test_training_length_requires_exactly_one_of_bytes_or_steps():
    from src.train.train import training_length

    assert training_length({"total_bytes": 1000}) == (1000, None)
    assert training_length({"total_steps": 10}) == (None, 10)
    for bad in ({}, {"total_bytes": 1, "total_steps": 1}):
        with pytest.raises(ValueError, match="どちらか一方"):
            training_length(bad)


@pytest.mark.parametrize("max_norm", [None, 0.05])
def test_microbatches_with_different_valid_labels_match_one_batch(max_norm):
    """固定分母の backward + 有効 label 数の補正 = 全 byte を等重みにした 1 batch の勾配 (clip 込み)."""
    from src.train.train import scale_and_clip_grads_

    torch.manual_seed(0)
    head = torch.nn.Linear(8, 5)
    x = torch.randn(3, 6, 8)
    labels = torch.randint(0, 5, (3, 6))
    labels[0, 1:] = -100   # micro 0 は有効 1 個、micro 2 は 6 個
    labels[1, 3:] = -100

    ref = torch.nn.functional.cross_entropy(head(x).flatten(0, 1), labels.flatten(), ignore_index=-100)
    ref_grads = torch.autograd.grad(ref, list(head.parameters()))
    if max_norm:
        norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in ref_grads]))
        ref_grads = [g * min(1.0, max_norm / (float(norm) + 1e-6)) for g in ref_grads]

    head.zero_grad()
    grad_accum = labels.size(0)
    valid = None
    for m in range(grad_accum):
        loss = torch.nn.functional.cross_entropy(
            head(x[m]), labels[m], ignore_index=-100, reduction="sum",
        ) / (grad_accum * labels[m].numel())
        loss.backward()
        n = (labels[m] != -100).sum()
        valid = n if valid is None else valid + n
    scale_and_clip_grads_(head.parameters(), grad_accum * labels[0].numel() / valid.float(), max_norm)
    for p, want in zip(head.parameters(), ref_grads):
        assert torch.allclose(p.grad, want, atol=1e-6)


def test_fixed_denominator_weights_bytes_equally_across_frame_lengths():
    """枠の長さが違う micro-batch でも、step 共通の固定分母 + 有効 label 数の補正で全 byte 等重み."""
    from src.train.train import scale_and_clip_grads_

    torch.manual_seed(1)
    head = torch.nn.Linear(8, 5)
    micro = [(torch.randn(1, 4, 8), torch.randint(0, 5, (1, 4))),
             (torch.randn(1, 9, 8), torch.randint(0, 5, (1, 9)))]
    micro[1][1][0, 6:] = -100
    xs = torch.cat([x.flatten(0, 1) for x, _ in micro])
    ys = torch.cat([y.flatten() for _, y in micro])
    ref = torch.nn.functional.cross_entropy(head(xs), ys, ignore_index=-100)
    ref_grads = torch.autograd.grad(ref, list(head.parameters()))

    head.zero_grad()
    denom = len(micro) * 9  # grad_accum × 行数 × max_bytes
    valid = None
    for x, y in micro:
        loss = torch.nn.functional.cross_entropy(head(x[0]), y[0], ignore_index=-100, reduction="sum") / denom
        loss.backward()
        n = (y != -100).sum()
        valid = n if valid is None else valid + n
    scale_and_clip_grads_(head.parameters(), denom / valid.float(), None)
    for p, want in zip(head.parameters(), ref_grads):
        assert torch.allclose(p.grad, want, atol=1e-6)
