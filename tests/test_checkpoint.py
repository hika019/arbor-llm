from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
import torch
import yaml

from src.train.checkpoint import CheckpointManager, CheckpointMeta
from src.checkpoint_paths import REFERENCE_FORMAT, resolve_checkpoint_reference


def test_portable_checkpoint_reference_and_absolute_lookup(tmp_path):
    step = tmp_path / "step_0000000003"
    step.mkdir()
    reference = tmp_path / "latest"
    reference.write_text(json.dumps({"format": REFERENCE_FORMAT, "target": step.name}), encoding="utf-8")
    manager = CheckpointManager(tmp_path, async_save=False)
    assert resolve_checkpoint_reference(reference) == step.resolve()
    assert manager.resolve("latest") == step.resolve()
    assert manager.resolve(str(reference)) == step.resolve()


@pytest.mark.parametrize("value", [[], {"format": REFERENCE_FORMAT, "target": "../step_0000000003"}])
def test_checkpoint_reference_rejects_invalid_target(tmp_path, value):
    reference = tmp_path / "latest"
    reference.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid checkpoint reference"):
        resolve_checkpoint_reference(reference)


def _model() -> torch.nn.Module:
    return torch.nn.Linear(3, 2, bias=False)


def _optimizer(model: torch.nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=1e-3)


def test_checkpoint_round_trip_and_symlinks(tmp_path):
    model = _model()
    optimizer = _optimizer(model)
    manager = CheckpointManager(tmp_path, keep_last_k=2, keep_every_n_steps=None, async_save=True)

    manager.save(model, optimizer, None, {"offset": 1}, CheckpointMeta(global_step=1), is_best=True)
    manager.save(model, optimizer, None, {"offset": 2}, CheckpointMeta(global_step=2))
    manager.save(model, optimizer, None, {"offset": 3}, CheckpointMeta(global_step=3), is_final=True)

    assert manager.resolve("latest") == (tmp_path / "step_0000000003").resolve()
    assert manager.resolve("best") == (tmp_path / "step_0000000001").resolve()
    assert manager.resolve("final") == (tmp_path / "step_0000000003").resolve()

    restored = _model()
    meta, dataloader_state = manager.load("best", restored, map_location="cpu")
    assert meta.global_step == 1
    assert dataloader_state == {"offset": 1}


def test_checkpoint_refuses_to_overwrite_existing_step(tmp_path):
    model = _model()
    optimizer = _optimizer(model)
    manager = CheckpointManager(tmp_path, keep_last_k=2, keep_every_n_steps=None, async_save=False)

    meta = CheckpointMeta(global_step=1)
    manager.save(model, optimizer, None, None, meta)

    with pytest.raises(FileExistsError):
        manager.save(model, optimizer, None, None, meta)


def test_checkpoint_writes_config_and_repro_metadata(tmp_path):
    model = _model()
    optimizer = _optimizer(model)
    manager = CheckpointManager(tmp_path, keep_last_k=2, keep_every_n_steps=None, async_save=False)
    cfg = {"run_name": "unit", "speed": {"micro_batch_size": 4}}
    meta = CheckpointMeta(
        global_step=7,
        config_hash="abc123",
        git_sha="deadbeef",
        git_dirty=True,
        extra={"run": {"config_path": "configs/unit.yaml"}},
    )

    manager.save(model, optimizer, None, None, meta, config=cfg)

    step_dir = tmp_path / "step_0000000007"
    assert yaml.safe_load((step_dir / "config.yaml").read_text()) == cfg
    meta_json = json.loads((step_dir / "meta.json").read_text())
    assert meta_json["config_hash"] == "abc123"
    assert meta_json["git_sha"] == "deadbeef"
    assert meta_json["git_dirty"] is True
    assert meta_json["extra"]["run"]["config_path"] == "configs/unit.yaml"


def test_checkpoint_meta_preserves_unknown_fields_in_extra():
    meta = CheckpointMeta.from_dict({"global_step": 1, "future_field": "kept"})

    assert meta.global_step == 1
    assert meta.extra["future_field"] == "kept"


def test_checkpoint_creation_time_records_save_and_survives_metadata_update(tmp_path):
    model = _model()
    manager = CheckpointManager(tmp_path, async_save=False)
    before = datetime.now(timezone.utc)
    # Reusing metadata from an older checkpoint must not reuse its save date.
    meta = CheckpointMeta(global_step=1, created_at_utc="2000-01-01T00:00:00+00:00")
    step = manager.save(model, _optimizer(model), None, None, meta)
    saved = json.loads((step / "meta.json").read_text())
    date = datetime.fromisoformat(saved["created_at_utc"])
    assert before <= date <= datetime.now(timezone.utc)
    assert date.utcoffset().total_seconds() == 0
    manager.update_metadata(step, CheckpointMeta(global_step=1, best_loss=0.5))
    restored, _ = manager.load(1, _model(), map_location="cpu")
    assert restored.created_at_utc == saved["created_at_utc"]


def test_legacy_checkpoint_creation_time_stays_unknown(tmp_path):
    assert CheckpointMeta.from_dict({"global_step": 1}).created_at_utc is None
    model = _model()
    manager = CheckpointManager(tmp_path, async_save=False)
    step = manager.save(model, _optimizer(model), None, None, CheckpointMeta(global_step=1))
    saved = json.loads((step / "meta.json").read_text())
    saved.pop("created_at_utc")
    (step / "meta.json").write_text(json.dumps(saved))
    manager.update_metadata(step, CheckpointMeta(global_step=1, created_at_utc="2000-01-01T00:00:00+00:00"))
    restored, _ = manager.load(1, _model(), map_location="cpu")
    assert restored.created_at_utc is None


def test_async_save_snapshots_before_mutation(tmp_path):
    """The background write must use a CPU snapshot taken at save()-call time,
    not whatever the live tensors look like when the thread actually runs."""
    model = _model()
    optimizer = _optimizer(model)
    with torch.no_grad():
        model.weight.fill_(1.0)
    # give AdamW some state so optimizer_state actually has tensors to snapshot
    optimizer.zero_grad()
    model(torch.ones(1, 3)).sum().backward()
    optimizer.step()

    manager = CheckpointManager(tmp_path, keep_last_k=2, keep_every_n_steps=None, async_save=True)
    weight_at_save_time = model.weight.detach().clone()
    manager.save(model, optimizer, None, None, CheckpointMeta(global_step=1))

    # Mutate live model/optimizer state right after save() returns, exactly
    # like the training loop's next micro-batch would.
    with torch.no_grad():
        model.weight.fill_(999.0)
    for state in optimizer.state.values():
        for v in state.values():
            if torch.is_tensor(v):
                v.fill_(999.0)

    manager.wait_for_pending_save()

    restored = _model()
    meta, _ = manager.load(1, restored, map_location="cpu")
    assert meta.global_step == 1
    assert torch.equal(restored.weight, weight_at_save_time), (
        "checkpoint captured the post-save mutation instead of the save()-time snapshot"
    )


def test_final_save_is_synchronous(tmp_path):
    model = _model()
    optimizer = _optimizer(model)
    manager = CheckpointManager(tmp_path, keep_last_k=2, keep_every_n_steps=None, async_save=True)

    manager.save(model, optimizer, None, None, CheckpointMeta(global_step=1), is_final=True)

    # No wait_for_pending_save() call: files must already exist on disk.
    assert (tmp_path / "step_0000000001" / "model.safetensors").exists()
    assert manager._thread is None


def test_force_sync_save_is_synchronous(tmp_path):
    model = _model()
    optimizer = _optimizer(model)
    manager = CheckpointManager(tmp_path, keep_last_k=2, keep_every_n_steps=None, async_save=True)

    manager.save(model, optimizer, None, None, CheckpointMeta(global_step=1), force_sync=True)

    assert (tmp_path / "step_0000000001" / "model.safetensors").exists()
    assert manager._thread is None


def test_async_save_exception_surfaces_on_wait(tmp_path, monkeypatch):
    import src.train.checkpoint as checkpoint_mod

    def boom(*args, **kwargs):
        raise RuntimeError("disk full (simulated)")

    monkeypatch.setattr(checkpoint_mod, "safe_save", boom)

    model = _model()
    optimizer = _optimizer(model)
    manager = CheckpointManager(tmp_path, keep_last_k=2, keep_every_n_steps=None, async_save=True)
    manager.save(model, optimizer, None, None, CheckpointMeta(global_step=1))

    with pytest.raises(RuntimeError, match="background checkpoint save failed"):
        manager.wait_for_pending_save()


def test_validation_metadata_updates_without_rewriting_checkpoint(tmp_path):
    model = _model()
    optimizer = _optimizer(model)
    manager = CheckpointManager(
        tmp_path, keep_last_k=2, keep_every_n_steps=None, async_save=True
    )
    recovery_meta = CheckpointMeta(
        global_step=10,
        best_loss=2.0,
        extra={"validation": None, "validation_status": "pending"},
    )
    step_dir = manager.save(model, optimizer, None, None, recovery_meta)
    manager.wait_for_pending_save()
    weights_mtime = (step_dir / "model.safetensors").stat().st_mtime_ns

    validated_meta = CheckpointMeta(
        global_step=10,
        best_loss=1.5,
        extra={
            "validation": {"mean_bpb": 1.5},
            "validation_status": "complete",
        },
    )
    manager.update_metadata(step_dir, validated_meta, is_best=True)

    assert (step_dir / "model.safetensors").stat().st_mtime_ns == weights_mtime
    on_disk = CheckpointMeta.from_dict(json.loads((step_dir / "meta.json").read_text()))
    assert on_disk.best_loss == 1.5
    assert on_disk.extra["validation_status"] == "complete"
    assert manager.resolve("best") == step_dir.resolve()


def test_recovery_checkpoint_is_durable_before_validation_failure(tmp_path):
    """validationが例外終了しても、直前stepの完全なcheckpointからresumeできる."""
    model = _model()
    optimizer = _optimizer(model)
    manager = CheckpointManager(
        tmp_path, keep_last_k=2, keep_every_n_steps=None, async_save=True
    )
    expected = model.weight.detach().clone()
    meta = CheckpointMeta(
        global_step=20,
        best_loss=1.0,
        extra={"validation": None, "validation_status": "pending"},
    )

    manager.save(model, optimizer, None, {"offset": 20}, meta)
    manager.wait_for_pending_save()  # training loop must do this before validation
    with pytest.raises(RuntimeError, match="validation crash"):
        raise RuntimeError("validation crash")

    restored = _model()
    loaded_meta, dl_state = manager.load("latest", restored, map_location="cpu")
    assert loaded_meta.global_step == 20
    assert loaded_meta.extra["validation_status"] == "pending"
    assert dl_state == {"offset": 20}
    assert torch.equal(restored.weight, expected)


def test_update_metadata_accepts_save_returned_path_with_relative_root(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    model = _model()
    optimizer = _optimizer(model)
    manager = CheckpointManager(
        "checkpoints", keep_last_k=2, keep_every_n_steps=None, async_save=False
    )
    step_dir = manager.save(
        model, optimizer, None, None, CheckpointMeta(global_step=3)
    )

    manager.update_metadata(
        step_dir,
        CheckpointMeta(global_step=3, best_loss=0.75),
        is_best=True,
    )

    assert manager.resolve("best") == (tmp_path / step_dir).resolve()
    meta = json.loads((step_dir / "meta.json").read_text())
    assert meta["best_loss"] == 0.75
