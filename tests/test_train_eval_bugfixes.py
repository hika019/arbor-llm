"""Regression tests for training and evaluation bugs fixed before 1B evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import save_file as safe_save

import src.data.eval_split as eval_split
from src.checkpoint_paths import REFERENCE_FORMAT
from src.data.byte_dataset import ByteStreamDataset, build_byte_dataloader
from src.data.patch_packer import PatchPacker, PrefetchedPacker
from src.eval.cloze import ClozeDoc, evaluate_cloze
from src.eval.metrics import byte_metrics
from src.eval.multiple_choice import evaluate_mc, selftest
from src.eval.probes import score_completion
from src.eval.run_downstream import _load_model, _resolve_eval_dtype
from src.eval.tasks import MCDoc
from src.model.arbor import ArborConfig, ArborModel, ByteLM
from src.train.checkpoint import CheckpointManager
from src.train.optim import AdamWFP32, build_scheduler
from src.train.train import rebase_scheduler_lr, resolve_config_for_run


def _tiny_entropy_arbor(*, max_bytes: int = 64, seq_patches: int = 16) -> ArborModel:
    cfg = ArborConfig.from_dict(
        {
            "vocab_size": 260,
            "max_bytes": max_bytes,
            "seq_patches": seq_patches,
            "patching_mode": "entropy",
            "min_patch_len": 1,
            "max_patch_len": None,
            "entropy_threshold": 5.5,
            "entropy_model": {
                "vocab_size": 260,
                "max_bytes": max(max_bytes, 128),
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


def test_arbor_train_keeps_entropy_model_eval():
    model = _tiny_entropy_arbor()
    assert model.entropy_model is not None
    assert not model.entropy_model.training

    model.train(True)
    assert model.training
    assert not model.entropy_model.training

    model.eval()
    assert not model.training
    assert not model.entropy_model.training

    model.train()
    assert model.training
    assert not model.entropy_model.training


def test_arbor_forward_rejects_patch_starts_overflow_and_shape_mismatch():
    model = _tiny_entropy_arbor(max_bytes=32, seq_patches=4).eval()
    x = torch.randint(4, 260, (2, 16))
    overflow_starts = torch.zeros_like(x, dtype=torch.bool)
    overflow_starts[0, [0, 3, 6, 9, 12]] = True  # 5 patches > seq_patches=4
    overflow_starts[1, [0, 4]] = True
    with pytest.raises(ValueError, match="exceeding seq_patches=4"):
        model(x, overflow_starts)

    wrong_shape = torch.zeros((2, 12), dtype=torch.bool)
    with pytest.raises(ValueError, match="patch_starts shape"):
        model(x, wrong_shape)


def test_checkpoint_manager_resolve_accepts_existing_relative_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root_a = tmp_path / "checkpoints" / "a"
    other_run = tmp_path / "logs" / "b"
    step_dir = other_run / "step_0000000005"
    step_dir.mkdir(parents=True)
    latest_ref = other_run / "latest"
    latest_ref.write_text(
        json.dumps({"format": REFERENCE_FORMAT, "target": "step_0000000005"}),
        encoding="utf-8",
    )

    mgr = CheckpointManager(root_a, async_save=False)
    assert mgr.resolve("logs/b/step_0000000005").resolve() == step_dir.resolve()
    assert mgr.resolve("logs/b/latest").resolve() == step_dir.resolve()


def test_resolve_config_for_run_supports_saved_checkpoint_configs(tmp_path):
    ckpt_dir = tmp_path / "step_0000000010"
    ckpt_dir.mkdir()
    (ckpt_dir / "meta.json").write_text("{}", encoding="utf-8")
    saved_cfg_path = ckpt_dir / "config.yaml"

    self_contained = {
        "entropy_lm_config_resolved": "entropy_lm.yaml",
        "model": {
            "patching_mode": "entropy",
            "entropy_model": {"hidden_size": 32},
        },
    }
    resolved = resolve_config_for_run(self_contained, saved_cfg_path, allow_saved_inline=True)
    assert resolved["model"]["entropy_model"] == {"hidden_size": 32}
    assert "entropy_lm_config" not in resolved

    legacy_saved = {
        "entropy_lm_config": "nonexistent_relative_entropy_lm.yaml",
        "model": {
            "patching_mode": "entropy",
            "entropy_model": {"hidden_size": 32},
        },
    }
    resolved_legacy = resolve_config_for_run(legacy_saved, saved_cfg_path, allow_saved_inline=True)
    assert resolved_legacy["model"]["entropy_model"] == {"hidden_size": 32}
    assert "entropy_lm_config" not in resolved_legacy
    assert resolved_legacy["entropy_lm_config_resolved"] == "nonexistent_relative_entropy_lm.yaml"

    user_dir = tmp_path / "configs"
    user_dir.mkdir()
    with pytest.raises(ValueError, match="二重管理は禁止"):
        resolve_config_for_run(legacy_saved, user_dir / "arbor.yaml", allow_saved_inline=False)


def test_rebase_lr_on_resume_respects_consumed_bytes_progress():
    p = torch.nn.Parameter(torch.ones(4))
    opt = AdamWFP32([p], lr=1.0e-3, weight_decay=0.1, backend="eager")
    consumed = {"bytes": 0}
    optim_cfg = {
        "scheduler": "wsd",
        "lr": 1.0e-3,
        "weight_decay": 0.1,
        "weight_decay_decay_phase": 0.0,
        "warmup_steps": 2,
        "decay_start_ratio": 0.5,
        "decay_end_ratio": 1.0,
        "decay_shape": "linear",
        "min_lr_ratio": 0.1,
        "total_bytes": 1000,
    }
    sched = build_scheduler(
        opt,
        optim_cfg,
        progress=lambda step: min(1.0, consumed["bytes"] / 1000),
    )
    for _ in range(4):
        consumed["bytes"] += 100
        sched.step()
    # Now at step=4, consumed=400 (stable phase) -> advance into decay phase (750/1000)
    consumed["bytes"] = 750
    sched.step()
    saved_opt = opt.state_dict()
    saved_sched = sched.state_dict()

    p2 = torch.nn.Parameter(torch.ones(4))
    opt2 = AdamWFP32([p2], lr=2.0e-4, weight_decay=0.1, backend="eager")
    consumed2 = {"bytes": 0}
    sched2 = build_scheduler(
        opt2,
        {**optim_cfg, "lr": 2.0e-4},
        progress=lambda step: min(1.0, consumed2["bytes"] / 1000),
    )
    opt2.load_state_dict(saved_opt)
    sched2.load_state_dict(saved_sched)
    # Restore consumed bytes BEFORE rebasing LR (matching train.py fix)
    consumed2["bytes"] = 750
    lrs = rebase_scheduler_lr(opt2, sched2, 2.0e-4)

    # Progress = 0.75 is halfway through linear decay [0.5, 1.0] -> factor = 0.1 + 0.9 * 0.5 = 0.55
    assert lrs[0] == pytest.approx(2.0e-4 * 0.55)
    assert opt2.param_groups[0]["lr"] == pytest.approx(2.0e-4 * 0.55)
    assert opt2.param_groups[0]["weight_decay"] == pytest.approx(0.0)


def test_cosine_warmup_with_byte_clock_has_no_drop_at_warmup_end():
    p = torch.nn.Parameter(torch.ones(4))
    opt = AdamWFP32([p], lr=1.0e-3, backend="eager")
    consumed = {"bytes": 0}
    sched = build_scheduler(
        opt,
        {
            "scheduler": "cosine_warmup",
            "warmup_steps": 4,
            "min_lr_ratio": 0.1,
            "decay_end_ratio": 1.0,
        },
        progress=lambda step: min(1.0, consumed["bytes"] / 1000),
    )
    lrs = [sched.get_last_lr()[0]]
    for _ in range(4):
        consumed["bytes"] += 50
        sched.step()
        lrs.append(sched.get_last_lr()[0])
    # At step=4 (warmup complete), LR must reach full peak 1.0e-3 rather than jumping down.
    assert lrs[-1] == pytest.approx(1.0e-3)
    consumed["bytes"] = 1000
    sched.step()
    assert sched.get_last_lr()[0] == pytest.approx(1.0e-4)


def test_eval_split_skips_file_sources_and_applies_filters(tmp_path):
    validation_cfg = {
        "max_batches": 2,
        "micro_batch_size": 1,
        "domains": {
            "raw_file": {"source": f"file:{tmp_path / 'val.bin'}"},
        },
    }
    data_cfg = {"context_length": 16, "micro_batch_size": 1}
    assert eval_split.eval_doc_hashes(validation_cfg, data_cfg, cache_dir=tmp_path) == frozenset()

    spec = eval_split.domain_spec(
        {
            "source": "parquet",
            "data_files": ["a.parquet"],
            "min_score": 3.0,
            "score_column": "edu_score",
            "conversation_column": "messages",
        },
        validation_cfg,
        data_cfg,
    )
    assert spec["data_files"] == ["a.parquet"]
    assert spec["min_score"] == 3.0
    assert spec["score_column"] == "edu_score"
    assert spec["conversation_column"] == "messages"

    rows = [
        {"messages": [{"content": "low"}], "edu_score": 1.0},
        {"messages": [{"content": "hi"}, {"content": "there"}], "edu_score": 4.0},
    ]
    hashes = eval_split.collect_hashes({**spec, "bytes": 100}, rows=iter(rows))
    assert hashes == [eval_split.doc_hash("hi\n\nthere").hex()]


def test_byte_dataset_validation_keeps_short_last_batch_and_single_source_fields(tmp_path):
    raw_file = tmp_path / "sample.bin"
    raw_file.write_bytes(bytes(range(64)))
    loader = build_byte_dataloader(
        {
            "source": f"file:{raw_file}",
            "context_length": 16,
            "micro_batch_size": 4,
            "num_workers": 0,
            "pin_memory": False,
        },
        split="validation",
    )
    assert loader.drop_last is False
    train_loader = build_byte_dataloader(
        {
            "source": f"file:{raw_file}",
            "context_length": 16,
            "micro_batch_size": 4,
            "num_workers": 0,
            "pin_memory": False,
        },
        split="train",
    )
    assert train_loader.drop_last is True

    ds = ByteStreamDataset(
        source="parquet",
        context_length=16,
        data_files=["foo.parquet"],
        min_score=2.5,
        score_column="quality",
        conversation_column="turns",
        max_epochs=2,
    )
    assert ds.data_files == ["foo.parquet"]
    assert ds.min_score == 2.5
    assert ds.score_column == "quality"
    assert ds.conversation_column == "turns"
    assert ds.max_epochs == 2


def test_prefetched_packer_pause_allows_exclusive_access():
    model = _tiny_entropy_arbor(max_bytes=32, seq_patches=4).eval()
    packer = PatchPacker(
        model.cfg,
        model.entropy_model,
        chunk_len=16,
        device=torch.device("cpu"),
        use_autocast=False,
    )
    chunks = [{"input_ids": torch.randint(4, 260, (2, 16)), "source_id": torch.tensor([0, 0])} for _ in range(8)]
    packer.set_source(iter(chunks))
    prefetched = PrefetchedPacker(packer, rows=1, depth=2, mode="overlap")
    try:
        batch = next(prefetched)
        assert batch["input_ids"].shape[0] == 1
        with prefetched.pause():
            # Main thread can run entropy_model safely while worker is paused.
            ent = model.entropy_model.next_byte_entropy(batch["input_ids"])
            assert ent.shape == batch["input_ids"].shape
        batch2 = next(prefetched)
        assert batch2["input_ids"].shape[0] == 1
    finally:
        prefetched.close()


def test_downstream_mc_cloze_and_probes_handle_entropy_arbor_truncation_and_mode_restore():
    model = _tiny_entropy_arbor(max_bytes=64, seq_patches=32)
    model.train(True)
    device = torch.device("cpu")

    # Context exceeds max_bytes=64 so left-truncation must prevent crash.
    long_ctx = "The quick brown fox jumps over the lazy dog. " * 4
    docs = [
        MCDoc(question="", context=long_ctx, choices=[" alpha", " beta", " gamma"], label=0),
        MCDoc(question="", context="Short prompt:", choices=[" yes", " no"], label=1),
    ]
    metrics = evaluate_mc(model, docs, "", device=device, dtype=torch.float32, batch_size=2, patch_size=16)
    assert metrics["n"] == 2
    assert model.training is True
    assert model.entropy_model.training is False

    st = selftest(model, docs, "", device=device, dtype=torch.float32, batch_size=2, patch_size=16)
    assert st["order_gap_nats"] < 1e-5
    assert model.training is True
    assert model.entropy_model.training is False

    cloze_docs = [
        ClozeDoc(context=long_ctx, target="tail"),
        ClozeDoc(context="Hello ", target="world"),
    ]
    cm = evaluate_cloze(model, cloze_docs, device=device, dtype=torch.float32, batch_size=2, patch_size=16)
    assert cm["n"] == 2
    assert model.training is True
    assert model.entropy_model.training is False

    probe = score_completion(model, long_ctx, "end", device=device, dtype=torch.float32)
    assert probe["bytes"] == 3
    assert model.training is True
    assert model.entropy_model.training is False

    with pytest.raises(ValueError, match="must not be empty"):
        evaluate_mc(model, [], "", device=device, dtype=torch.float32, batch_size=2, patch_size=16)
    with pytest.raises(ValueError, match="must not be empty"):
        evaluate_cloze(model, [], device=device, dtype=torch.float32, batch_size=2, patch_size=16)
    with pytest.raises(ValueError, match="empty target"):
        evaluate_cloze(model, [ClozeDoc(context="abc", target="")], device=device, dtype=torch.float32, batch_size=2, patch_size=16)


def test_metrics_respects_custom_eos_and_byte_offset():
    logits = torch.zeros(1, 4, 260)
    inputs = torch.tensor([[10, 11, 9, 12]])
    labels = torch.tensor([[11, 9, 12, 13]])
    m = byte_metrics(logits, labels, inputs=inputs, eos_token_id=9, byte_offset=10)
    # Raw byte targets are >=10: labels 11, 12, 13 (3 raw bytes); label 9 is special EOS.
    assert m["raw_byte_count"] == 3.0
    assert m["objective_count"] == 4.0


def test_show_entropy_threshold_stats_loads_from_arbor_checkpoint(tmp_path):
    from scripts.show_entropy_threshold_stats import load_entropy_model

    model = _tiny_entropy_arbor(max_bytes=64, seq_patches=16).eval()
    ckpt_dir = tmp_path / "step_0000000001"
    ckpt_dir.mkdir()
    safe_save({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(ckpt_dir / "model.safetensors"))
    latest_ref = tmp_path / "latest"
    latest_ref.write_text(
        json.dumps({"format": REFERENCE_FORMAT, "target": "step_0000000001"}),
        encoding="utf-8",
    )

    loaded = load_entropy_model(model.cfg.entropy_model, 64, latest_ref, torch.device("cpu"))
    for k, v in model.entropy_model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[k], v)


def test_run_downstream_loads_arbor_and_byte_lm_checkpoints_and_resolves_dtype(tmp_path):
    assert _resolve_eval_dtype("auto", {"speed": {"precision": "bf16"}}, torch.device("cpu")) == torch.float32
    assert _resolve_eval_dtype("auto", {"speed": {"precision": "bf16"}}, torch.device("cuda")) == torch.bfloat16

    # 1) Arbor checkpoint via JSON reference
    arbor = _tiny_entropy_arbor(max_bytes=64, seq_patches=16).eval()
    arbor_step = tmp_path / "arbor_run" / "step_0000000002"
    arbor_step.mkdir(parents=True)
    arbor_cfg = {
        "model": {
            "arch": "arbor",
            **{k: getattr(arbor.cfg, k) for k in arbor.cfg.__dataclass_fields__},
        },
        "speed": {"precision": "fp32"},
    }
    arbor_cfg["model"]["hash_ngram_sizes"] = list(arbor.cfg.hash_ngram_sizes)
    (arbor_step / "config.yaml").write_text(yaml.safe_dump(arbor_cfg, allow_unicode=True), encoding="utf-8")
    (arbor_step / "meta.json").write_text(json.dumps({"global_step": 2}), encoding="utf-8")
    safe_save({k: v.detach().cpu().contiguous() for k, v in arbor.state_dict().items()}, str(arbor_step / "model.safetensors"))
    arbor_latest = arbor_step.parent / "latest"
    arbor_latest.write_text(
        json.dumps({"format": REFERENCE_FORMAT, "target": "step_0000000002"}),
        encoding="utf-8",
    )
    loaded_arbor, meta, _, dtype = _load_model(arbor_latest, torch.device("cpu"), "auto")
    assert isinstance(loaded_arbor, ArborModel)
    assert meta["global_step"] == 2
    assert dtype == torch.float32

    # 2) ByteLM checkpoint
    lm_cfg = dict(arbor.cfg.entropy_model, arch="byte_lm")
    lm = ByteLM(lm_cfg).eval()
    lm_step = tmp_path / "lm_run" / "step_0000000003"
    lm_step.mkdir(parents=True)
    (lm_step / "config.yaml").write_text(
        yaml.safe_dump({"model": lm_cfg, "speed": {"precision": "fp32"}}, allow_unicode=True),
        encoding="utf-8",
    )
    (lm_step / "meta.json").write_text(json.dumps({"global_step": 3}), encoding="utf-8")
    safe_save({k: v.detach().cpu().contiguous() for k, v in lm.state_dict().items()}, str(lm_step / "model.safetensors"))
    loaded_lm, meta_lm, _, dtype_lm = _load_model(lm_step, torch.device("cpu"), "auto")
    assert isinstance(loaded_lm, ByteLM)
    assert meta_lm["global_step"] == 3
    assert dtype_lm == torch.float32


def test_atomic_symlink_falls_back_to_reference_file_on_eopnotsupp(tmp_path, monkeypatch):
    import errno
    from src.checkpoint_paths import resolve_checkpoint_reference
    from src.train.checkpoint import _atomic_symlink

    step_dir = tmp_path / "step_0000000042"
    step_dir.mkdir()

    def raise_eopnotsupp(self, target):
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(Path, "symlink_to", raise_eopnotsupp)
    link = tmp_path / "latest"
    _atomic_symlink(link, step_dir.name)

    assert link.is_file() and not link.is_symlink()
    assert resolve_checkpoint_reference(link) == step_dir.resolve()

