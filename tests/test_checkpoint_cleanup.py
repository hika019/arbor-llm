import json
import sys

import pytest

from scripts import cleanup_undated_checkpoints as cleanup


@pytest.mark.parametrize("meta, expected", [
    ({}, False),
    ({"created_at_utc": None}, False),
    ({"created_at_utc": "2026-12-04"}, False),
    ({"created_at_utc": "yesterday"}, False),
    ({"created_at_utc": "2026-12-04T13:00:00Z"}, True),
    ({"created_at": "2026-12-04T22:00:00+09:00"}, True),
])
def test_creation_date_requires_explicit_timezone(meta, expected):
    assert cleanup.has_creation_date(meta) is expected


def test_cleanup_preserves_dated_models_data_and_external_symlinks(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    logs = root / "logs"
    old = logs / "run" / "step_0000000001"
    new = logs / "run" / "step_0000000002"
    for path, meta in [(old, {}), (new, {"created_at_utc": "2026-12-04T13:00:00Z"})]:
        path.mkdir(parents=True)
        (path / "model.safetensors").write_bytes(b"weights")
        (path / "meta.json").write_text(json.dumps(meta))
    (logs / "patch_eval_data.pt").write_bytes(b"dataset")
    external = tmp_path / "external"
    external.mkdir()
    (external / "model.safetensors").write_bytes(b"external weights")
    (logs / "external").symlink_to(external, target_is_directory=True)
    (old.parent / "latest").write_text(json.dumps(dict(format="arbor.checkpoint-reference.v1", target=old.name)))
    manifest = root / "manifest.json"
    monkeypatch.setattr(cleanup, "__file__", str(root / "scripts" / "cleanup.py"))
    monkeypatch.setattr(sys, "argv", ["cleanup.py", "--manifest", str(manifest), "--apply"])
    cleanup.main()
    assert not old.exists()
    assert (new / "model.safetensors").read_bytes() == b"weights"
    assert (logs / "patch_eval_data.pt").read_bytes() == b"dataset"
    assert (external / "model.safetensors").read_bytes() == b"external weights"
    assert not (old.parent / "latest").exists()
    entries = json.loads(manifest.read_text())["entries"]
    assert len(entries) == 1 and entries[0]["status"] == "deleted"
