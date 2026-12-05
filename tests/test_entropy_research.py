import hashlib
import json
import math

import numpy as np
import pytest
import torch

from src.eval.entropy_research import (DistributionComparison, PredictionAccumulator,
                                      paired_document_bpb_ci, utf8_annotations,
                                      prediction_statistics, distribution_statistics)


def test_bulk_statistics_match_reference_masks_bins_and_scores():
    torch.manual_seed(7)
    logits = torch.randn(2, 32, 260)
    labels = torch.randint(4, 260, (2, 32))
    labels[:, :3] = torch.tensor([[-100, 2, 3], [-100, 0, 1]])
    mask = torch.arange(64).reshape(2, 32) % 3 != 0
    old, new = PredictionAccumulator(), PredictionAccumulator()
    old.update(logits, labels, mask)
    primitives, _ = prediction_statistics(logits, labels)
    new.update_numpy(primitives.double().numpy(), labels.numpy(), mask.numpy())
    a, b = old.finalize(), new.finalize()
    for key in ("count", "raw_byte_bpb", "top1_accuracy", "top5_accuracy", "multiclass_brier", "ece_h"):
        assert a[key] == pytest.approx(b[key], abs=1e-6)
    assert [row["count"] for row in a["bins"]] == [row["count"] for row in b["bins"]]
    other = logits + .2*torch.randn_like(logits)
    forced = torch.arange(64).reshape(2, 32) % 7 == 0
    reference, bulk = DistributionComparison(), DistributionComparison()
    reference.update(logits, other, labels, forced)
    stats = distribution_statistics(logits.flatten(0, 1).log_softmax(-1), other.flatten(0, 1).log_softmax(-1), labels)
    bulk.update_numpy(stats.numpy(), labels.numpy(), forced.numpy())
    a, b = reference.finalize(), bulk.finalize()
    for key in ("count", "boundary_eligible_count", "entropy_mae", "boundary_jaccard", "bpb_delta_b_minus_a", "jensen_shannon_nats"):
        assert a[key] == pytest.approx(b[key], abs=1e-6)


def test_uniform_prediction_and_raw_byte_denominator():
    metrics = PredictionAccumulator(minimum_bin_count=1)
    metrics.update(torch.zeros(1, 7, 260), torch.tensor([[4, 259, 2, 3, 1, -100, 4]]))
    out = metrics.finalize()
    assert out["count"] == 3
    assert out["raw_byte_bpb"] == pytest.approx(math.log2(260))
    assert out["multiclass_brier"] == pytest.approx(1-1/260)
    assert out["ece_h"] < 2e-6
    assert sum(b["count"] for b in out["bins"]) == 3
    assert not out["threshold_sufficient"]


def test_calibration_reports_signed_overconfidence():
    logits = torch.full((1, 2, 260), -20.)
    logits[:, :, 4] = 10
    accumulator = PredictionAccumulator()
    accumulator.update(logits, torch.tensor([[5, 5]]))
    assert accumulator.finalize()["signed_calibration_error"] > 29


def test_identical_distributions_and_forced_boundaries():
    logits = torch.zeros(1, 3, 260)
    comparison = DistributionComparison()
    comparison.update(logits, logits, torch.tensor([[4, 5, 2]]), torch.tensor([[True, False, True]]))
    out = comparison.finalize()
    assert out["count"] == 2
    assert out["boundary_eligible_count"] == 1
    assert out["boundary_jaccard"] == 1
    assert out["jensen_shannon_nats"] == 0
    assert out["bpb_delta_b_minus_a"] == 0


def test_utf8_positions_and_prefix_support_constraints():
    masks, low, high = utf8_annotations("Aéあ😀\U0010ffff0\n!")
    assert masks["ascii"].sum() == 4
    assert masks["utf8_2_byte_2"].sum() == 1
    assert masks["utf8_3_byte_3"].sum() == 1
    assert masks["utf8_4_byte_4"].sum() == 2
    assert low[7] == 0x90  # F0 second byte
    assert high[11] == 0x8F  # F4 second byte
    assert low[0] == -1
    assert masks["emoji_scalar_range"].sum() == 4


def test_paired_bootstrap_is_byte_weighted():
    result = paired_document_bpb_ci([0, 0], [math.log(2), 100*math.log(2)], [1, 100], repeats=50)
    assert result["delta_bpb"] == pytest.approx(1)
    assert result["lower95"] == pytest.approx(1)
    assert result["upper95"] == pytest.approx(1)
    with pytest.raises(ValueError):
        paired_document_bpb_ci([1], [1], [0])


def test_stream_logits_full_parity_and_causality():
    from src.model.arbor import ByteLM
    torch.manual_seed(19)
    lm = ByteLM(dict(hidden_size=16, num_heads=2, num_kv_heads=1, intermediate_size=32,
                     num_hidden_layers=2, max_bytes=64, attention_window=4, bitnet=False)).eval()
    ids = torch.randint(0, 260, (1, 23))
    full = lm(ids).logits
    k = torch.zeros(2, 1, 1, 4, 8)
    v = torch.zeros_like(k)
    n_valid = 0
    pieces = []
    for start in range(0, ids.size(1), 3):
        chunk = ids[:, start:start+3]
        valid = torch.arange(4)[None] >= 4-n_valid
        logits, k, v = lm.logits_stream(chunk, k, v, valid, torch.tensor([chunk.size(1)]))
        pieces.append(logits)
        n_valid = min(4, n_valid+chunk.size(1))
    torch.testing.assert_close(torch.cat(pieces, 1), full, atol=2e-6, rtol=1e-5)
    altered = ids.clone()
    altered[:, 15:] = (altered[:, 15:]+1) % 260
    torch.testing.assert_close(full[:, :15], lm(altered).logits[:, :15], atol=0, rtol=0)


def test_exact_local_snapshot_detects_mutation_and_split_swaps(tmp_path):
    from src.data.byte_dataset import ByteStreamDataset
    files = []
    declared = {}
    for split in ("train", "validation", "test"):
        path = tmp_path / f"{split}.parquet"
        path.write_bytes(split.encode())
        files.append(dict(path=path.name, split=split, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        declared[split] = [str(path)]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(status="ready", files=files)))
    source = dict(path="parquet", data_files=declared, local_manifest=str(manifest),
                  local_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    ByteStreamDataset(sources=[source], packing="document", resume_mode="exact")
    swapped = source | {"data_files": declared | {"train": declared["test"], "test": declared["train"]}}
    with pytest.raises(ValueError, match="file set mismatch"):
        ByteStreamDataset(sources=[swapped], resume_mode="exact")
    (tmp_path / "train.parquet").write_bytes(b"mutated")
    with pytest.raises(ValueError, match="file hash mismatch"):
        ByteStreamDataset(sources=[source], resume_mode="exact")


@pytest.mark.parametrize("raw_budget", [False, True])
def test_raw_byte_stage_stop_resume_and_milestone_retention(tmp_path, monkeypatch, raw_budget):
    import sys
    import yaml
    from src.train.train import main
    corpus = tmp_path / "corpus"
    corpus.write_bytes(b"abcdefgh"*64)
    run = tmp_path / "run"
    cfg = dict(seed=4, model=dict(arch="byte_lm", hidden_size=16, num_heads=2, num_kv_heads=1,
        intermediate_size=32, num_hidden_layers=1, max_bytes=8, bitnet=False),
        data=dict(source="file:"+str(corpus), context_length=8, packing="document", resume_mode="exact",
                  num_workers=0, pin_memory=False),
        optim=dict(optimizer="adamw", state_precision="fp32", lr=.001, scheduler="wsd", total_steps=20,
                   warmup_steps=10, grad_clip=1.),
        speed=dict(device="cpu", precision="fp32", torch_compile=False, micro_batch_size=1,
                   grad_accum_steps=1, cpu_prefetch_depth=0, cuda_prefetch=False),
        checkpoint=dict(dir=str(run), save_every_steps=20, keep_last_k=1, async_save=False,
                        raw_byte_milestones=[8, 12]), logging=dict(log_every_steps=1),
        validation=dict(enabled=False), sampling=dict(enabled=False))
    config = tmp_path / "config.yaml"
    if raw_budget:
        cfg["optim"].update(total_steps=2, warmup_steps=1, total_raw_byte_targets=24)
    config.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(config), "--stop-after-raw-bytes", "12"])
    main()
    metadata = json.loads((run / "latest" / "meta.json").read_text())
    assert metadata["global_step"] == 2
    assert metadata["extra"]["consumed_raw_byte_targets"] == 16
    assert metadata["extra"]["raw_byte_milestones_at_step"] == [12]
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(config), "--resume", "latest",
                                      "--stop-after-raw-bytes", "24"])
    main()
    metadata = json.loads((run / "latest" / "meta.json").read_text())
    assert metadata["global_step"] == 3
    assert metadata["extra"]["consumed_raw_byte_targets"] == 24
    assert metadata["extra"]["source_raw_counters"] == [[24, 24]]
    if raw_budget:
        assert metadata["extra"]["training_budget_version"] == "raw_targets_v1"
        assert metadata["extra"]["scheduler_clock"] == "optimizer_steps"
        assert metadata["global_step"] > cfg["optim"]["total_steps"]
    assert (run / "step_0000000001").is_dir()
    assert (run / "step_0000000002").is_dir()


def test_heldout_evaluator_streaming_and_paired_checkpoint(tmp_path):
    from types import SimpleNamespace
    import pyarrow as pa
    import pyarrow.parquet as pq
    from safetensors.torch import save_file
    import yaml
    from src.model.arbor import ByteLM
    from scripts.evaluate_entropy_research import evaluate
    config = dict(model=dict(arch="byte_lm", hidden_size=16, num_heads=2, num_kv_heads=1,
        intermediate_size=32, num_hidden_layers=2, max_bytes=64, attention_window=4, bitnet=False))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.yaml").write_text(yaml.safe_dump(config))
    (checkpoint / "meta.json").write_text("{}")
    save_file(ByteLM(config["model"]).state_dict(), str(checkpoint / "model.safetensors"))
    snapshot = tmp_path / "snapshot"
    folder = snapshot / "source_00"
    folder.mkdir(parents=True)
    texts = ["abcあ😀\n", "é0!日本語"]
    path = folder / "validation.parquet"
    pq.write_table(pa.table({"text": texts}), path)
    (folder / "manifest.json").write_text(json.dumps(dict(files=[dict(path=path.name,
        split="validation", sha256=hashlib.sha256(path.read_bytes()).hexdigest())])))
    (snapshot / "data_manifest.json").write_text(json.dumps(dict(status="ready", sources=[dict(index=0)])))
    output = tmp_path / "evaluation.json"
    evaluate(SimpleNamespace(checkpoint=checkpoint, compare=checkpoint, snapshot=snapshot, output=output,
                              split="validation", device="cpu", chunk=16, bootstrap=20))
    report = json.loads(output.read_text())
    assert report["status"] == "complete"
    assert report["aggregate"]["count"] == sum(len(t.encode()) for t in texts)-1
    domain = report["domains"]["source_00"]
    assert domain["checkpoint_comparison"]["bpb_delta_b_minus_a"] == 0
    assert domain["paired_checkpoint_delta_bpb_ci"]["upper95"] == 0
    assert domain["continuation_prefix_support"]["count"] > 0
    assert not domain["raw_target_goal_met"]
    assert report["execution_audit"]["causality"]["past_logits_bitwise_equal"]
    assert domain["storage_precision_comparison"]["count"] == report["aggregate"]["count"]
    assert report["heldout_identity_sha256"]
    assert report["evaluation_version"] == "arbor.entropy_evaluation.v2"
    for name in ("full_distribution", "raw_conditional", "patching"):
        assert report["calibration"][name] == domain["calibration"][name]
    assert report["calibration"]["full_distribution"]["count"] == domain["objective"]["count"]
    assert report["calibration"]["patching"]["ece_h"] == report["aggregate"]["ece_h"]


def test_three_calibrations_have_explicit_populations_and_normalization():
    from src.eval.entropy_research import CalibrationAccumulator, raw_conditional_statistics
    logits = torch.full((1, 5, 260), -12.)
    logits[:, :, 2] = 4.  # Deliberately large EOS mass, unlike conditional raw.
    logits[:, :, 4:] = 0.
    labels = torch.tensor([[2, 4, 259, -100, 2]])
    primary, logp = prediction_statistics(logits, labels)
    conditional = raw_conditional_statistics(logp, labels)
    metrics = CalibrationAccumulator()
    metrics.update_numpy(primary.numpy(), conditional.numpy(), labels.numpy())
    result = metrics.finalize()
    assert result["full_distribution"]["count"] == 4
    assert result["raw_conditional"]["count"] == result["patching"]["count"] == 2
    assert result["raw_conditional"]["entropy_mean"] == pytest.approx(math.log(256))
    assert result["raw_conditional"]["ece_h"] < 1e-5
    assert result["patching"]["ece_h"] > .5
    legacy = PredictionAccumulator()
    legacy.update_numpy(primary.numpy(), labels.numpy())
    assert result["patching"]["ece_h"] == legacy.finalize()["ece_h"]


def test_raw_conditional_is_stable_when_raw_mass_underflows():
    from src.eval.entropy_research import raw_conditional_statistics
    logits = torch.zeros(1, 1, 260)
    logits[..., 2] = 1000
    _, logp = prediction_statistics(logits, torch.tensor([[4]]))
    values = raw_conditional_statistics(logp, torch.tensor([[4]]))
    torch.testing.assert_close(values, torch.full((2, 1), math.log(256)))


def test_snapshot_deduplicates_across_sources_and_splits(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml
    from scripts.snapshot_entropy_research import source_snapshot
    out = tmp_path / "snapshot"
    out.mkdir()
    sources = []
    for index, texts in enumerate((["val0", "test0", "train0"], ["val0", "val1", "test1", "train1"])):
        path = tmp_path / f"input{index}.parquet"
        pq.write_table(pa.table({"text": texts}), path)
        sources.append(dict(path="parquet", data_files=str(path)))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(dict(data=dict(sources=sources))))
    assert source_snapshot(config, out, 0, 4, 4) == 0
    assert source_snapshot(config, out, 1, 4, 4) == 0
    second = json.loads((out / "source_01/manifest.json").read_text())
    assert second["duplicates"] == 1
    texts_by_split = {split: set() for split in ("train", "validation", "test")}
    for manifest in out.glob("source_*/manifest.json"):
        for file in json.loads(manifest.read_text())["files"]:
            texts_by_split[file["split"]].update(pq.read_table(manifest.parent/file["path"])["text"].to_pylist())
    assert not texts_by_split["train"] & texts_by_split["validation"]
    assert not texts_by_split["train"] & texts_by_split["test"]
    assert not texts_by_split["validation"] & texts_by_split["test"]


def test_real_parquet_snapshot_exact_shuffle_resume(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from src.data.byte_dataset import ByteStreamDataset
    path = tmp_path / "train.parquet"
    pq.write_table(pa.table({"text": [f"document {i} 日本語" for i in range(30)]}), path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(status="ready", files=[dict(path=path.name, split="train",
        sha256=hashlib.sha256(path.read_bytes()).hexdigest())])))
    source = dict(path="parquet", data_files=dict(train=[str(path)]), max_epochs=1,
        local_manifest=str(manifest), local_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    kwargs = dict(sources=[source], context_length=16, packing="document", shuffle_buffer=4,
                  resume_mode="exact", seed=4)
    dataset = ByteStreamDataset(**kwargs)
    iterator = iter(dataset)
    for _ in range(5):
        next(iterator)
    state = dataset.state_dict()
    expected = [next(iterator) for _ in range(6)]
    restored = ByteStreamDataset(**kwargs)
    restored.load_state_dict(state)
    restored_iterator = iter(restored)
    actual = [next(restored_iterator) for _ in range(6)]
    for a, b in zip(actual, expected):
        for key in ("input_ids", "labels", "source_id"):
            assert torch.equal(a[key], b[key])


def test_extension_never_repeats_old_train_or_heldout_documents(tmp_path):
    import sqlite3
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml
    from scripts.snapshot_entropy_research import source_snapshot
    from scripts.extend_entropy_snapshot import extend_source
    before, after = tmp_path / "before", tmp_path / "after"
    before.mkdir()
    after.mkdir()
    sources = []
    for i, texts in enumerate((["val0", "test0", "train0", "train1", "train2"],
                               ["val0", "val1", "test1", "train1", "train2", "train3"])):
        path = tmp_path / f"input{i}.parquet"
        pq.write_table(pa.table({"text": texts}), path)
        sources.append(dict(path="parquet", data_files=str(path)))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(dict(data=dict(sources=sources))))
    for i in range(2):
        assert source_snapshot(config, before, i, 4, 4) == 0
    with sqlite3.connect(before / "document_hashes.sqlite") as old, sqlite3.connect(after / "document_hashes.sqlite") as new:
        old.backup(new)
    for i in range(2):
        extend_source(before, after, i, 4)
    def texts(root, split):
        return {t for path in root.glob(f"source_*/{split}/*.parquet") for t in pq.read_table(path)["text"].to_pylist()}
    assert texts(after, "train") == {"train2", "train3"}
    assert not texts(after, "train") & (texts(before, "train") | texts(before, "validation") | texts(before, "test"))
    assert texts(after, "validation") == texts(before, "validation")
    assert texts(after, "test") == texts(before, "test")


def test_shortlist_keeps_quality_learning_potential_and_calibrated_cost():
    from scripts.select_entropy_research import shortlist
    records = [dict(model="best_quality", bpb=1., decode_ms=8, tail_bpb_improvement=.1, calibration_targets_met=True),
               dict(model="still_learning", bpb=1.5, decode_ms=4, tail_bpb_improvement=.5, calibration_targets_met=False),
               dict(model="cheap_calibrated", bpb=1.8, decode_ms=2, tail_bpb_improvement=.05, calibration_targets_met=True),
               dict(model="cheap_uncalibrated", bpb=2., decode_ms=1, tail_bpb_improvement=.01, calibration_targets_met=False)]
    result = shortlist(records)
    assert result["selected"] == ["best_quality", "still_learning", "cheap_calibrated"]
    assert "no final model" in result["decision"]


def test_checkpoint_comparison_never_uses_future_or_incomplete_weights(tmp_path):
    from scripts.evaluate_entropy_research import previous_milestone
    for name, step, milestone in (("step_0000000001", 1, [100]), ("step_0000000002", 2, []),
                                  ("step_0000000003", 3, [300]), ("step_0000000004", 4, [500]),
                                  ("step_0000000002.tmp", 2, [200])):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "meta.json").write_text(json.dumps(dict(global_step=step,
            extra=dict(raw_byte_milestones_at_step=milestone))))
    assert previous_milestone(tmp_path / "step_0000000003") == tmp_path / "step_0000000001"


def test_continue_reuses_verified_training_instead_of_retraining(tmp_path, monkeypatch):
    import scripts.run_entropy_research as runner
    from scripts.make_entropy_size_configs import SIZES
    folder = tmp_path / "runs/small_19m"
    latest = folder / "latest"
    latest.mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    config = tmp_path / "configs/small_19m.yaml"
    config.write_text("fixed config")
    weights = latest / "model.safetensors"
    weights.write_bytes(b"unchanged saved weights")
    (latest / "meta.json").write_text(json.dumps(dict(extra=dict(consumed_raw_byte_targets=1_000_000_000))))
    (folder / "training_stdout.log").write_text("training completed")
    (folder / "run_manifest.json").write_text(json.dumps(dict(status="trained", config_sha256=runner.digest(config),
                                                            checkpoint_sha256=runner.digest(weights))))
    evaluated, remaining = [], []
    monkeypatch.setattr(runner, "evaluate_saved_stage", lambda folder, snapshot: evaluated.append(folder))
    monkeypatch.setattr(runner, "run", lambda output, snapshot, models, *args: remaining.extend(models))
    runner.continue_completed_training(tmp_path, tmp_path, None, 1_000_000_000, None, 8)
    assert evaluated == [folder]
    assert remaining == [label for label in SIZES if label != "small_19m"]
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights changed"):
        runner.continue_completed_training(tmp_path, tmp_path, None, 1_000_000_000, None, 8)
