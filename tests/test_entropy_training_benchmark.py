import pytest

from scripts.bench_entropy_training import summarize


def test_steady_throughput_uses_counts_and_elapsed_time():
    def row(step, seconds, count):
        return dict(step=step, interval_steps=10, interval_seconds=seconds,
                    raw_byte_targets=count, cuda_peak_allocated_bytes=512,
                    cuda_peak_reserved_bytes=1024)
    rows = [row(10, 100, 100), row(20, 50, 100)]
    rows += [row(step, 1 if step == 30 else 2, 1000) for step in range(30, 121, 10)]
    result = summarize(rows, 20, 100)
    assert result["complete"]
    assert result["steady_steps"] == 100
    assert result["valid_raw_bytes_s"] == pytest.approx(10000 / 19)
    assert result["optimizer_step_wall_ms"] == pytest.approx(190)


def test_partial_or_empty_run_is_not_a_completed_benchmark():
    assert not summarize([], 20, 100)["complete"]
    result = summarize([dict(step=30, interval_steps=10, interval_seconds=2,
                            raw_byte_targets=123, cuda_peak_allocated_bytes=512,
                            cuda_peak_reserved_bytes=1024)], 20, 100)
    assert not result["complete"]
    assert result["steady_steps"] == 10


def test_trainer_benchmark_counts_raw_targets_excluding_specials(tmp_path, monkeypatch):
    import json
    import sys
    import torch
    import yaml
    import src.data.byte_dataset as data
    from src.train.train import main

    batch = dict(input_ids=torch.full((1, 8), 4),
                 labels=torch.tensor([[-100, 0, 1, 2, 3, 4, 259, 4]]))
    monkeypatch.setattr(data, "build_byte_dataloader", lambda *a, **k: [batch] * 4)
    cfg = dict(seed=4,
        model=dict(arch="byte_lm", hidden_size=16, num_heads=2, num_kv_heads=1,
                   intermediate_size=32, num_hidden_layers=1, max_bytes=8, bitnet=False),
        data=dict(source="unused", context_length=8, packing="document", num_workers=0, pin_memory=False),
        optim=dict(optimizer="adamw", state_precision="fp32", lr=0.001, scheduler="wsd",
                   total_steps=2, warmup_steps=0, grad_clip=1.0),
        speed=dict(device="cpu", precision="fp32", torch_compile=False,
                   micro_batch_size=1, grad_accum_steps=2, cpu_prefetch_depth=0, cuda_prefetch=False),
        checkpoint=dict(dir=str(tmp_path / "checkpoints"), save_every_steps=10, async_save=False),
        logging=dict(log_every_steps=1), validation=dict(enabled=False), sampling=dict(enabled=False))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(config), "--benchmark-steps", "2"])
    main()
    metrics = next((tmp_path / "logs").glob("benchmark_*.jsonl"))
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    assert len(rows) == 2
    for row in rows:
        assert row["interval_steps"] == 1
        assert row["raw_byte_targets"] == 6
        assert row["raw_byte_targets_s"] == pytest.approx(6 / row["interval_seconds"])
    assert not list((tmp_path / "checkpoints").rglob("*.safetensors"))
