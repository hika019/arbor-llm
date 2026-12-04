"""Correctness regressions from the development review (CPU, no datasets)."""
import pytest
import torch
import yaml
from safetensors.torch import save_file

from src.model.arbor import ArborByteGenerator, ArborConfig, ArborModel, _LayerKVCache, build_arbor
from src.train.train import entropy_patching_metadata, initialize_distributed


def tiny(mode="entropy"):
    return dict(
        patching_mode=mode, max_bytes=32, seq_patches=16, patch_size=4,
        hidden_size=16, num_heads=2, num_kv_heads=1, intermediate_size=32,
        num_hidden_layers=1, local_hidden_size=16, local_num_heads=2,
        local_num_kv_heads=1, local_intermediate_size=32,
        num_local_encoder_layers=1, num_local_decoder_layers=1,
        cross_attn_k=1, cross_attn_heads=2, hash_ngram_sizes=[], bitnet=False,
        entropy_model=dict(hidden_size=16, num_heads=2, num_kv_heads=1,
                           intermediate_size=32, num_hidden_layers=1),
    )


@pytest.mark.parametrize("mode", ["entropy", "entropy_char"])
@pytest.mark.parametrize("path", [None, "missing"])
def test_fresh_entropy_requires_checkpoint(mode, path, tmp_path):
    cfg = tiny(mode)
    cfg["entropy_model_ckpt"] = None if path is None else str(tmp_path / path)
    with pytest.raises((ValueError, FileNotFoundError), match="entropy_model_ckpt"):
        build_arbor(cfg)


def test_static_does_not_need_entropy_checkpoint():
    assert build_arbor(tiny("static")).entropy_model is None


@pytest.mark.parametrize("bad", ["corrupt", "missing_keys", "shape"])
def test_fresh_entropy_rejects_bad_weights(tmp_path, bad):
    path = tmp_path / "model.safetensors"
    if bad == "corrupt":
        path.write_bytes(b"corrupt")
    else:
        state = ArborModel(ArborConfig.from_dict(tiny())).entropy_model.state_dict()
        if bad == "missing_keys":
            state.pop("embed.weight")
        else:
            state["embed.weight"] = torch.zeros(1, 16)
        save_file(state, str(path))
    from safetensors import SafetensorError
    with pytest.raises((RuntimeError, SafetensorError)):
        build_arbor(dict(tiny(), entropy_model_ckpt=str(tmp_path)))


def test_fresh_entropy_loads_exact_weights(tmp_path):
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(dict(model=dict(tiny()["entropy_model"], arch="byte_lm"))),
        encoding="utf-8",
    )
    original = ArborModel(ArborConfig.from_dict(tiny())).entropy_model.state_dict()
    save_file(original, str(tmp_path / "model.safetensors"))
    model = build_arbor(dict(tiny(), entropy_model_ckpt=str(tmp_path)))
    assert all(torch.equal(v, model.entropy_model.state_dict()[k]) for k, v in original.items())
    assert all(not p.requires_grad for p in model.entropy_model.parameters())


def test_entropy_char_rest_requires_its_head_checkpoint(tmp_path):
    save_file(ArborModel(ArborConfig.from_dict(tiny())).entropy_model.state_dict(),
              str(tmp_path / "model.safetensors"))
    with pytest.raises(FileNotFoundError, match="char_rest_head"):
        build_arbor(dict(tiny("entropy_char"), entropy_char_rest=True,
                         entropy_model_ckpt=str(tmp_path)))


def test_inference_restores_embedded_entropy_without_external_weights(tmp_path):
    from src.infer.generate import load_inference_model

    cfg = dict(tiny(), entropy_model_ckpt=str(tmp_path / "unavailable_external"))
    original = ArborModel(ArborConfig.from_dict(cfg)).eval()
    save_file(original.state_dict(), str(tmp_path / "model.safetensors"))
    restored = load_inference_model(tmp_path, {"model": cfg}, torch.device("cpu"),
                                    dtype=torch.float32, freeze_bitlinear=False)
    ids = torch.tensor([[1, 101, 102]])
    with torch.inference_mode():
        torch.testing.assert_close(restored(ids).logits, original(ids).logits, atol=0, rtol=0)


@pytest.mark.parametrize("change", ["attention_window", "rope_theta", "ffn_activation", "arch", "token"])
def test_entropy_checkpoint_rejects_semantic_mismatch(tmp_path, change):
    cfg = tiny()
    saved = dict(cfg["entropy_model"], arch="byte_lm")
    data = {}
    if change == "token":
        data["byte_offset"] = 5
    else:
        saved[change] = dict(attention_window=4, rope_theta=10000.0,
                             ffn_activation="relu2", arch="arbor")[change]
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(dict(model=saved, data=data)), encoding="utf-8")
    save_file(ArborModel(ArborConfig.from_dict(cfg)).entropy_model.state_dict(),
              str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="entropy_model_ckpt"):
        build_arbor(dict(cfg, entropy_model_ckpt=str(tmp_path)))


def test_entropy_metadata_fingerprints_loaded_weights_and_boundaries():
    model = ArborModel(ArborConfig.from_dict(tiny()))
    first = entropy_patching_metadata(model, torch.float32)
    assert first == entropy_patching_metadata(model, torch.float32)
    with torch.no_grad():
        model.entropy_model.embed.weight[0, 0] += 1
    assert first["weight_sha256"] != entropy_patching_metadata(model, torch.float32)["weight_sha256"]
    assert first["context_policy"] == "source_lane_continuous_including_eos"


@pytest.mark.parametrize("bad_external", ["missing", "corrupt"])
def test_embedded_restore_ignores_external_entropy_checkpoint(tmp_path, bad_external):
    state = ArborModel(ArborConfig.from_dict(tiny())).state_dict()
    if bad_external == "corrupt":
        (tmp_path / "model.safetensors").write_bytes(b"corrupt")
    restored = build_arbor(dict(tiny(), entropy_model_ckpt=str(tmp_path)),
                           load_entropy_weights=False)
    restored.load_state_dict(state, strict=True)
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in state.items())
    state.pop("entropy_model.embed.weight")
    with pytest.raises(RuntimeError, match="entropy_model.embed.weight"):
        restored.load_state_dict(state, strict=True)


def test_multigpu_rejected_before_process_group_initialization(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(torch.distributed, "init_process_group",
                        lambda **kw: pytest.fail("must fail before creating a process group"))
    with pytest.raises(RuntimeError, match="Single GPU"):
        initialize_distributed()


def test_cache_trim_zero_clears_kv_and_can_append_again():
    cache = _LayerKVCache()
    kv = torch.randn(1, 2, 4, 8)
    cache.append(kv, kv + 1)
    cache.trim(0)
    assert cache.size() == 0
    k, v = cache.append(kv[:, :, :1], kv[:, :, :1] + 1)
    assert k.size(2) == v.size(2) == 1


def test_cache_rejects_negative_trim():
    with pytest.raises(ValueError):
        _LayerKVCache().trim(-1)


@pytest.mark.parametrize("mode", ["static", "entropy", "entropy_char"])
@pytest.mark.parametrize("window", [None, 1])
def test_cached_documents_match_full_forward(mode, window):
    torch.manual_seed(13)
    cfg = dict(tiny(mode), local_attn_window=window, min_patch_len=1, num_hidden_layers=2,
               max_patch_len=None, entropy_threshold=5.56,
               hash_ngram_sizes=[3], hash_ngram_vocab=31)
    model = ArborModel(ArborConfig.from_dict(cfg)).eval()
    ids = [1, 101, 102, 2, 2, 1, 0xE3 + 4, 0x81 + 4, 0x82 + 4, 103, 2, 104]
    gen = ArborByteGenerator(model)
    with torch.inference_mode():
        for i, token in enumerate(ids):
            cached = gen.push(token)
            full = model(torch.tensor([ids[:i + 1]])).logits[0, -1]
            torch.testing.assert_close(cached, full, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("mode", ["static", "entropy", "entropy_char"])
def test_prefill_split_at_any_position_preserves_logits(mode):
    torch.manual_seed(17)
    model = ArborModel(ArborConfig.from_dict(tiny(mode))).eval()
    ids = [1, 101, 2, 1, 231, 133, 134, 102]
    full = model(torch.tensor([ids])).logits[0, -1]
    for split in range(1, len(ids)):
        gen = ArborByteGenerator(model)
        gen.prefill(ids[:split])
        actual = gen.prefill(ids[split:])
        torch.testing.assert_close(actual, full, atol=2e-5, rtol=1e-5)
