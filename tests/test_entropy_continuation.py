import json
import math

import pytest

from scripts.compare_entropy_continuation import paired
from scripts.prepare_entropy_research import digest


def test_continuation_evaluation_compares_the_previous_stage(tmp_path, monkeypatch):
    import scripts.run_entropy_research as runner
    folder = tmp_path / "run"
    checkpoint = folder / "step_0000000020"
    checkpoint.mkdir(parents=True)
    (checkpoint / "meta.json").write_text(json.dumps(dict(global_step=20,
        extra=dict(raw_byte_milestones_at_step=[2_000_000_000]))))
    (checkpoint / "model.safetensors").write_bytes(b"saved weights")
    (folder / "latest").symlink_to(checkpoint, target_is_directory=True)
    previous = str(tmp_path / "previous/latest")
    (folder / "run_manifest.json").write_text(json.dumps(dict(
        deliberate_data_stage_transition=dict(previous=previous))))
    (folder / "inference_cost.json").write_text(json.dumps(dict(
        checkpoint=dict(weight_sha256=digest(checkpoint / "model.safetensors")))))
    commands = []
    monkeypatch.setattr(runner.subprocess, "run", lambda command, **kwargs: commands.append(command))
    runner.evaluate_saved_stage(folder, tmp_path)
    assert len(commands) == 1
    assert commands[0][-2:] == ["--compare", previous]


def test_two_model_comparison_requires_paired_document_identities_and_counts():
    def evaluation(nll, count=10, sha="document"):
        return dict(domains=dict(source_00=dict(documents=[dict(sha256=sha, raw_count=count, nll=nll)])))
    ci = paired(evaluation(10*math.log(2)), evaluation(8*math.log(2)))
    assert ci["delta_bpb"] == pytest.approx(-.2)
    assert ci["lower95"] == pytest.approx(-.2)
    assert ci["upper95"] == pytest.approx(-.2)
    with pytest.raises(AssertionError):
        paired(evaluation(1), evaluation(1, count=20))
    with pytest.raises(AssertionError):
        paired(evaluation(1), evaluation(1, sha="different document"))
