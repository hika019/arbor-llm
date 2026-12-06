"""Regression tests for PROC-01, PROC-03, and PROC-04 in docs/arbor_1b_training_eval_audit_20261206.md."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import yaml

from src.model.arbor import ArborByteGenerator, ArborConfig, ArborModel, ArborOutput
from src.train.optim import (
    build_optimizer,
    build_scheduler,
    weight_decay_param_split,
)
from src.train.train import evaluate_validation, rebase_scheduler_lr


def _tiny_entropy_arbor() -> ArborModel:
    cfg = ArborConfig.from_dict(
        {
            "vocab_size": 260,
            "max_bytes": 64,
            "seq_patches": 16,
            "patching_mode": "entropy",
            "min_patch_len": 1,
            "max_patch_len": None,
            "entropy_threshold": 5.5,
            "entropy_model": {
                "vocab_size": 260,
                "max_bytes": 128,
                "hidden_size": 32,
                "num_heads": 4,
                "num_kv_heads": 2,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "attention_window": 32,
                "sub_norm": False,
                "ffn_activation": "swiglu",
                "rope_theta": 10000.0,
                "bitnet": False,
            },
            "hidden_size": 32,
            "num_heads": 4,
            "num_kv_heads": 2,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "local_hidden_size": 16,
            "local_num_heads": 4,
            "local_num_kv_heads": 4,
            "local_intermediate_size": 32,
            "num_local_encoder_layers": 1,
            "num_local_decoder_layers": 1,
            "cross_attn_k": 2,
            "cross_attn_heads": 4,
            "hash_ngram_sizes": (3, 4),
            "hash_ngram_vocab": 64,
            "bitnet": True,
            "global_attn_impl": "sdpa",
        }
    )
    torch.manual_seed(0)
    return ArborModel(cfg)


def test_proc01_weight_decay_param_split_excludes_embeddings_norms_and_1d():
    model = _tiny_entropy_arbor()
    decay, no_decay = weight_decay_param_split(model)
    names = {id(p): n for n, p in model.named_parameters()}
    decay_names = {names[id(p)] for p in decay}
    no_decay_names = {names[id(p)] for p in no_decay}

    assert len(decay) + len(no_decay) == len(list(model.parameters()))
    assert decay_names.isdisjoint(no_decay_names)

    # Embeddings, 1D global_bos, and all RMSNorm weights must be in no_decay.
    assert "byte_emb.weight" in no_decay_names
    assert "global_bos" in no_decay_names
    assert "hash_emb.tables.0.weight" in no_decay_names
    assert "hash_emb.tables.1.weight" in no_decay_names
    assert all(n in no_decay_names for n in names.values() if "norm" in n)
    assert all(p.ndim >= 2 for p in decay)

    # 2D linear / BitLinear projections stay in decay.
    assert "global_layers.0.attn.wq.weight" in decay_names
    assert "head.weight" in decay_names


@pytest.mark.parametrize("opt_name", ["adamw", "lion", "muon"])
def test_proc01_wsd_scheduler_preserves_zero_wd_on_no_decay_group(opt_name):
    model = _tiny_entropy_arbor()
    cfg = {
        "optimizer": opt_name,
        "state_precision": "fp32",
        "lr": 1e-3,
        "weight_decay": 0.1,
        "weight_decay_decay_phase": 0.0,
        "scheduler": "wsd",
        "warmup_steps": 2,
        "decay_start_ratio": 0.5,
        "decay_end_ratio": 1.0,
        "decay_shape": "linear",
        "min_lr_ratio": 0.1,
        "total_steps": 10,
    }
    if opt_name == "lion":
        cfg.pop("state_precision")
    opt = build_optimizer(model.parameters(), cfg, model=model)
    sched = build_scheduler(opt, cfg)

    decay_groups = [g for g in opt.param_groups if g.get("apply_weight_decay", True)]
    no_decay_groups = [g for g in opt.param_groups if not g.get("apply_weight_decay", True)]
    assert decay_groups and no_decay_groups

    # Stable phase: decay groups have wd=0.1, no_decay stays 0.0.
    for _ in range(4):
        sched.step()
    assert all(g["weight_decay"] == pytest.approx(0.1) for g in decay_groups)
    assert all(g["weight_decay"] == pytest.approx(0.0) for g in no_decay_groups)

    # Decay phase: decay groups switch to 0.0, no_decay remains 0.0.
    for _ in range(3):
        sched.step()
    assert all(g["weight_decay"] == pytest.approx(0.0) for g in decay_groups)
    assert all(g["weight_decay"] == pytest.approx(0.0) for g in no_decay_groups)

    # Roundtrip state_dict + rebase_scheduler_lr must preserve no_decay=0.0 even in stable phase.
    opt_saved = copy.deepcopy(opt.state_dict())
    opt2 = build_optimizer(model.parameters(), cfg, model=model)
    sched2 = build_scheduler(opt2, cfg)
    opt2.load_state_dict(opt_saved)
    sched2.last_epoch = 3  # stable phase
    rebase_scheduler_lr(opt2, sched2, 5e-4)
    for g in opt2.param_groups:
        expected_wd = 0.1 if g.get("apply_weight_decay", True) else 0.0
        assert g["weight_decay"] == pytest.approx(expected_wd)


def test_proc01_sparse_hash_emb_unused_rows_do_not_decay():
    model = _tiny_entropy_arbor().to(dtype=torch.bfloat16)
    opt = build_optimizer(
        model.parameters(),
        {
            "optimizer": "adamw",
            "state_precision": "fp32",
            "lr": 1e-2,
            "weight_decay": 0.1,
            "param_rounding": "stochastic",
        },
        model=model,
    )
    table = model.hash_emb.tables[0].weight
    norm_w = model.global_norm.weight
    linear_w = model.global_layers[0].attn.wq.weight

    table_before = table.detach().clone()
    norm_before = norm_w.detach().clone()
    linear_before = linear_w.detach().clone()

    for _ in range(5):
        # Simulate zero gradient (unreferenced hash rows / zero grad)
        table.grad = torch.zeros_like(table)
        norm_w.grad = torch.zeros_like(norm_w)
        linear_w.grad = torch.zeros_like(linear_w)
        opt.step()

    assert torch.equal(table.detach(), table_before)
    assert torch.equal(norm_w.detach(), norm_before)
    # 2D linear weight should still undergo decoupled weight decay.
    assert linear_w.detach().float().norm().item() < linear_before.float().norm().item()


def test_proc03_arbor_yaml_validation_text_filters_match_training():
    cfg = yaml.safe_load(Path("configs/arbor.yaml").read_text(encoding="utf-8"))
    sources = {s["id"]: s for s in cfg["data"]["sources"]}
    val_domains = cfg["validation"]["domains"]

    assert val_domains["ja_web"].get("text_filter") == sources["fineweb2_ja"].get("text_filter")
    assert val_domains["math"].get("text_filter") == sources["finemath_4plus"].get("text_filter")
    assert val_domains["code"].get("text_filter") == sources["opc_code_web"].get("text_filter")
    assert val_domains["ja_web"]["text_filter"]["preset"] == "ja_web_v1"
    assert val_domains["math"]["text_filter"]["preset"] == "en_web_quality_v1"
    assert val_domains["code"]["text_filter"]["preset"] == "en_web_quality_v1"

    # All HF sources and validation domains must be pinned to 40-char commit SHAs (PROC-03).
    for src in cfg["data"]["sources"]:
        rev = str(src.get("revision", ""))
        assert len(rev) == 40 and all(c in "0123456789abcdef" for c in rev), (src["id"], rev)
    for dom_name, dom in val_domains.items():
        rev = str(dom.get("revision", ""))
        assert len(rev) == 40 and all(c in "0123456789abcdef" for c in rev), (dom_name, rev)

    from src.eval.tasks import TASK_REVISIONS

    for repo, rev in TASK_REVISIONS.items():
        assert len(rev) == 40 and all(c in "0123456789abcdef" for c in rev), (repo, rev)


def test_proc03_evaluate_validation_reports_macro_mean_bpb():
    class FixedLogitModel(torch.nn.Module):
        def forward(self, ids):
            # Predict token 80 with high logit so domain A (labels=80) has lower bpb than domain B (labels=81).
            logits = torch.zeros(*ids.shape, 260)
            logits[..., 80] = 4.0
            return ArborOutput(logits)

    dom_a = [{"input_ids": torch.full((1, 8), 80), "labels": torch.full((1, 8), 80)}]
    dom_b = [{"input_ids": torch.full((1, 2), 81), "labels": torch.full((1, 2), 81)}]
    res = evaluate_validation(
        FixedLogitModel(),
        {"dom_a": dom_a, "dom_b": dom_b},
        torch.device("cpu"),
        torch.float32,
        False,
        1,
    )
    expected_macro = 0.5 * (res["dom_a_bpb"] + res["dom_b_bpb"])
    assert res["macro_mean_bpb"] == pytest.approx(expected_macro, rel=1e-6)
    # Pooled mean_bpb is weighted 8:2 toward dom_a, so it differs from macro_mean_bpb.
    assert res["mean_bpb"] < res["macro_mean_bpb"]


def test_proc04_arbor_to_bf16_keeps_frozen_entropy_model_fp32_and_generator_works():
    model = _tiny_entropy_arbor().to(dtype=torch.bfloat16).eval()

    # Main model parameters are BF16, while frozen entropy_model stays FP32.
    assert model.byte_emb.weight.dtype == torch.bfloat16
    assert model.global_layers[0].attn.wq.weight.dtype == torch.bfloat16
    assert model.entropy_model is not None
    assert all(p.dtype == torch.float32 for p in model.entropy_model.parameters())

    # Forward without patch_starts (on-the-fly entropy patching) and ArborByteGenerator must work cleanly.
    ids = [1, 80, 81, 82, 83, 84, 85, 86, 87, 88]
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        out = model(x)
    assert out.logits.shape == (1, len(ids), 260)
    assert torch.isfinite(out.logits).all()

    seq_gen = ArborByteGenerator(model)
    expected = [seq_gen.push(t) for t in ids]
    par_gen = ArborByteGenerator(model)
    got = par_gen.prefill(ids[:6])
    torch.testing.assert_close(got.float(), expected[5].float(), atol=5e-2, rtol=5e-2)
    for i in range(6, len(ids)):
        step_out = par_gen.push(ids[i])
        torch.testing.assert_close(step_out.float(), expected[i].float(), atol=5e-2, rtol=5e-2)
