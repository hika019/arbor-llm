"""PROC-02 / PROC-08 regression tests: local_attn_window=512 & CrossAttention/Global gradient flow."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.model.arbor import ArborByteGenerator, ArborConfig, ArborModel, RMSNorm
from src.model.bitlinear import BitLinear, install_arbor_projection_fusions


def _proxy_cfg(**overrides) -> ArborConfig:
    base = dict(
        vocab_size=260,
        max_bytes=256,
        seq_patches=20,
        patching_mode="static",
        patch_size=8,
        hidden_size=128,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=320,
        num_hidden_layers=20,
        local_hidden_size=64,
        local_num_heads=4,
        local_num_kv_heads=4,
        local_intermediate_size=192,
        num_local_encoder_layers=1,
        num_local_decoder_layers=2,
        local_attn_window=32,
        cross_attn_k=2,
        cross_attn_heads=4,
        decoder_cross_attn_all_layers=True,
        hash_ngram_sizes=(3, 4),
        hash_ngram_vocab=256,
        bitnet=True,
        activation_precision="int8",
    )
    base.update(overrides)
    return ArborConfig(**base)


def test_arbor_yaml_proc02_and_proc08_settings():
    cfg = yaml.safe_load(Path("configs/arbor.yaml").read_text(encoding="utf-8"))
    m = cfg["model"]
    assert m["local_attn_window"] == 512
    assert m["cross_attn_bitnet"] is False
    assert m["cross_attn_sub_norm"] is False
    assert m["decoder_cross_attn_norm_kv"] is False


def test_proc08_defaults_are_backward_compatible():
    cfg = _proxy_cfg()
    assert cfg.cross_attn_bitnet is None
    assert cfg.cross_attn_sub_norm is True
    assert cfg.decoder_cross_attn_norm_kv is True

    model = ArborModel(cfg)
    for xa in (*model.encoder_cross_attn, *model.decoder_cross_attn):
        assert isinstance(xa.wq, BitLinear)
        assert isinstance(xa.wk, BitLinear)
        assert isinstance(xa.wv, BitLinear)
        assert isinstance(xa.wo, BitLinear)
        assert isinstance(xa.attn_sub_norm, RMSNorm)
        assert isinstance(xa.norm_kv, RMSNorm)


def test_proc08_fp_cross_attn_structure_and_fusion_contract():
    cfg = _proxy_cfg(
        cross_attn_bitnet=False,
        cross_attn_sub_norm=False,
        decoder_cross_attn_norm_kv=False,
    )
    model = ArborModel(cfg)

    # Backbone & local transformer blocks remain BitLinear.
    assert isinstance(model.global_layers[0].attn.wq, BitLinear)
    assert isinstance(model.encoder_layers[0].attn.wq, BitLinear)
    assert isinstance(model.decoder_layers[0].attn.wq, BitLinear)

    # CrossAttention becomes FP nn.Linear without SubLN.
    for xa in (*model.encoder_cross_attn, *model.decoder_cross_attn):
        for proj in (xa.wq, xa.wk, xa.wv, xa.wo):
            assert type(proj) is nn.Linear
        assert xa.attn_sub_norm is None

    # Encoder cross-attn keeps norm_kv (attends to un-normalized h); decoder drops double norm.
    for xa in model.encoder_cross_attn:
        assert isinstance(xa.norm_kv, RMSNorm)
    for xa in model.decoder_cross_attn:
        assert xa.norm_kv is None

    # Projection fusion installer must still succeed without misclassifying CrossAttention.
    info = install_arbor_projection_fusions(model)
    assert info["qkv_groups"] > 0
    assert info["gate_up_groups"] > 0


def test_proc08_hf_config_and_export_fields_in_sync():
    from scripts.export_hf import _ARBOR_FIELDS as EXPORT_FIELDS
    from src.hf.modeling_arbor import ArborConfig as HFArborConfig
    from src.hf.modeling_arbor import _ARBOR_DEFAULTS, _ARBOR_FIELDS

    for field in ("cross_attn_bitnet", "cross_attn_sub_norm", "decoder_cross_attn_norm_kv"):
        assert field in _ARBOR_FIELDS
        assert field in _ARBOR_DEFAULTS
        assert field in EXPORT_FIELDS

    # Default HF config preserves legacy values.
    default_hf = HFArborConfig()
    assert default_hf.cross_attn_bitnet is None
    assert default_hf.cross_attn_sub_norm is True
    assert default_hf.decoder_cross_attn_norm_kv is True

    # Explicit PROC-08 HF config round-trips to ArborConfig.
    hf_cfg = HFArborConfig(
        hidden_size=128,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=320,
        num_hidden_layers=2,
        local_hidden_size=64,
        local_num_heads=4,
        local_num_kv_heads=4,
        local_intermediate_size=192,
        local_attn_window=32,
        cross_attn_bitnet=False,
        cross_attn_sub_norm=False,
        decoder_cross_attn_norm_kv=False,
    )
    arbor_cfg = ArborConfig.from_dict(hf_cfg.to_arbor_dict())
    assert arbor_cfg.local_attn_window == 32
    assert arbor_cfg.cross_attn_bitnet is False
    assert arbor_cfg.cross_attn_sub_norm is False
    assert arbor_cfg.decoder_cross_attn_norm_kv is False


def test_proc08_cached_inference_chunked_and_causality():
    torch.manual_seed(7)
    cfg = _proxy_cfg(
        num_hidden_layers=2,
        local_attn_window=16,
        cross_attn_bitnet=False,
        cross_attn_sub_norm=False,
        decoder_cross_attn_norm_kv=False,
    )
    model = ArborModel(cfg).eval()
    ids = torch.randint(4, 200, (1, 30))

    with torch.no_grad():
        full_logits = model(ids).logits

    # 1. Cached generator parity (prefill + incremental push).
    gen = ArborByteGenerator(model)
    prefill_len = 14
    out_prefill = gen.prefill(ids[0, :prefill_len].tolist())
    assert torch.allclose(out_prefill, full_logits[0, prefill_len - 1], atol=1e-4, rtol=1e-4)
    for t in range(prefill_len, ids.size(1)):
        step_logits = gen.push(int(ids[0, t]))
        assert torch.allclose(step_logits, full_logits[0, t], atol=1e-4, rtol=1e-4)

    # 2. Chunked cross-attention parity.
    model.cfg.cross_attn_impl = "chunked"
    with torch.no_grad():
        chunked_logits = model(ids).logits
    assert torch.allclose(chunked_logits, full_logits, atol=1e-5, rtol=1e-5)
    model.cfg.cross_attn_impl = "reference"

    # 3. Causality: mutating future bytes must not change earlier logits.
    mutated = ids.clone()
    mutated[0, 20:] = (mutated[0, 20:] + 17) % 240 + 4
    with torch.no_grad():
        mutated_logits = model(mutated).logits
    assert torch.allclose(mutated_logits[:, :20], full_logits[:, :20], atol=1e-5, rtol=1e-5)


def test_proc08_recovers_global_gradient_flow():
    def _measure(cfg: ArborConfig, steps: int = 20) -> dict[str, float]:
        torch.manual_seed(42)
        model = ArborModel(cfg)
        opt = torch.optim.AdamW(
            model.parameters(), lr=8e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1,
        )
        torch.manual_seed(123)
        m0 = torch.randint(4, 50, (1, 48))
        m1 = torch.randint(50, 100, (1, 48))
        x = torch.cat([m0.repeat(1, 3)[:, :128], m1.repeat(1, 3)[:, :128]], dim=0)

        def _elem_rms(mod: nn.Module) -> float:
            ps = [p for p in mod.parameters() if p.grad is not None]
            sq = sum(p.grad.float().pow(2).sum().item() for p in ps)
            n = sum(p.numel() for p in ps)
            return (sq / max(n, 1)) ** 0.5

        for step in range(steps + 1):
            opt.zero_grad()
            logits = model(x).logits
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), x[:, 1:].reshape(-1))
            loss.backward()
            if step == steps:
                return {
                    "decoder0": _elem_rms(model.decoder_layers[0]),
                    "global_to_local": _elem_rms(model.global_to_local),
                    "global_last": _elem_rms(model.global_layers[-1]),
                    "global_0": _elem_rms(model.global_layers[0]),
                }
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        raise AssertionError("unreachable")

    before = _measure(_proxy_cfg(num_hidden_layers=12))
    after = _measure(
        _proxy_cfg(
            num_hidden_layers=12,
            cross_attn_bitnet=False,
            cross_attn_sub_norm=False,
            decoder_cross_attn_norm_kv=False,
        )
    )

    # PROC-08 fix should substantially boost global layer gradient RMS and shrink decoder/global gap.
    assert after["global_to_local"] > before["global_to_local"] * 4.0
    assert after["global_last"] > before["global_last"] * 5.0
    assert after["global_0"] > before["global_0"] * 5.0
    ratio_before = before["decoder0"] / max(before["global_last"], 1e-30)
    ratio_after = after["decoder0"] / max(after["global_last"], 1e-30)
    assert ratio_after < ratio_before / 5.0
