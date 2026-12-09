"""No training, network access, or experiment outputs."""

import math
import time

import pytest
import torch

from scripts import run_proc08 as pilot
from scripts.proc08_measure import Observer, append, fingerprint, gradient_stats
from src.train.train import scale_and_clip_grads_


def test_observe_consumed_only_and_preclip(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 123)
    obs = Observer(tmp_path)
    obs.begin_step()
    for i in range(8):
        x = torch.tensor([[i]])
        obs.consumed(x, x + 1, x == 0)
        x.fill_(99)
    p = torch.nn.Parameter(torch.zeros(2))
    p.grad = torch.tensor([6.0, 8.0])
    norm = scale_and_clip_grads_([p], torch.tensor(0.5), 1.0)
    assert float(norm) == 5 and float(p.grad.norm()) == pytest.approx(1)
    with pytest.raises(ValueError):
        obs.before_update(float("nan"), norm, 0.001)
    obs.before_update(3.0, norm, 0.001)
    obs.updated(1, dict(bytes=8, raw_byte_targets=7), 8, time.perf_counter() - 1)
    (row,) = pilot.rows(tmp_path / "steps.jsonl")
    assert row["sha256"]["input_ids"] == fingerprint(torch.tensor([[i]]) for i in range(8))
    assert row["preclip_norm"] == 5 and row["peak_vram"] == 123
    assert row["raw_byte_targets"] == 7


def test_missing_grad_is_distinct_from_zero():
    module = torch.nn.Linear(2, 1, bias=False)
    assert gradient_stats(module)["finite"] is None
    module.weight.grad = torch.zeros_like(module.weight)
    assert gradient_stats(module)["rms"] == 0
    module.weight.grad.fill_(float("inf"))
    assert gradient_stats(module)["finite"] is False


def test_integrity_rejects_different_targets(tmp_path):
    pairs = [
        dict(domain=d, pair_id=f"{d}_{i}", documents=["a", "b"]) for d in pilot.DOMAINS for i in range(8)
    ]
    for i in range(1, 201):
        append(
            tmp_path / "steps.jsonl",
            step=i,
            sha256=dict.fromkeys(pilot.KEYS, "a" * 64),
            consumed_bytes=i,
            raw_byte_targets=i,
            seconds=1,
            bytes_per_second=1,
            loss=1,
            preclip_norm=1,
            lr=0.001,
        )
    for step in pilot.STEPS:
        obs = Observer(tmp_path)
        metrics = {"macro_mean_bpb": 1.0}
        cache = {}
        for d in (*pilot.DOMAINS, "mean"):
            n = 5 if d == "mean" else 1
            for key, value in dict(nll=math.log(2) * n, count=n, bpb=1).items():
                metrics[f"{d}_raw_byte_{key}"] = value
            cache[d] = [dict.fromkeys(pilot.KEYS, torch.tensor([42]))]
        obs.validated(step, metrics, cache, 1, 2)
        for pair in pairs:
            if pair["pair_id"].endswith("_0"):
                for m in pilot.MODULES:
                    append(
                        tmp_path / "gradients.jsonl",
                        **pair,
                        step=step,
                        module=m,
                        finite=True,
                        missing_parameters=0,
                    )
            for mode in ("normal", "zero", "swap"):
                for start in (0, 512):
                    append(
                        tmp_path / "interventions.jsonl",
                        **pair,
                        step=step,
                        condition=mode,
                        start=start,
                        nll=math.log(2),
                        raw_byte_count=1,
                        bpb=1,
                        sha256="b" * 64,
                    )
    pilot.verify(tmp_path, pairs)
    path = tmp_path / "interventions.jsonl"
    path.write_text(path.read_text().replace("b" * 64, "c" * 64, 1))
    with pytest.raises(ValueError, match="fineweb2_ja_0"):
        pilot.verify(tmp_path, pairs)


def test_partial_handoff_preserves_history(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "OUT", tmp_path)
    monkeypatch.setattr(pilot, "HANDOFF", tmp_path / "HANDOFF.json")
    old = dict(attempt_path="attempt_001", status="partial")
    pilot.save_json(pilot.HANDOFF, {"stages": {"0": {"status": "complete"}, "1": old}})
    assert pilot.finish(dict(reloaded={}), "stopped") == 1
    handoff = pilot.read_json(pilot.HANDOFF)
    assert handoff["stages"]["1"]["attempts"] == [old]
    assert handoff["completed_stages"] == [0] and handoff["missing"]
